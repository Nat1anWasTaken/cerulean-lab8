"""
Muon + AdamW with the optimizer state and work split across ranks (ZeRO stage 1), in
place of DDP's gradient all-reduce.

Under DDP every rank all-reduces the full gradients and then runs the whole optimizer
step: momentum, AdamW and the weight update over every parameter (BatchedMuon only
splits Newton-Schulz). With one micro batch per GPU, as on 16 GB200s, that step costs
~20 ms of a ~214 ms step, and it doesn't shrink with more GPUs. Here each rank updates
only the parameters it owns:

1. reduce_gradients(): a reduce-scatter averages the gradients and leaves each rank
   only its own share, already reduced. A ring all-reduce is a reduce-scatter followed
   by an all-gather, so this is half of DDP's all-reduce.
2. step(): each rank runs momentum, Newton-Schulz and AdamW on its share only.
3. step() ends with an all-gather of the updated weights, the other half of the
   all-reduce, so every rank holds the full, identical model for the next forward.

So the communication is the same as DDP's all-reduce, the optimizer work and state are
1 / world_size of it. The update is the same math as CombinedOptimizer([BatchedMuon,
AdamW]); only the order of floating-point sums differs (the reduce-scatter's, and
Newton-Schulz batched over other matrices), in the last bits.

How the parameters are split:

- Muon needs a whole matrix for Newton-Schulz, so every Muon matrix belongs to one
  rank: largest first, each to the rank with the fewest elements so far. A rank's
  matrices of one shape sit next to each other, so they form one [n, A, B] stack,
  orthogonalized with batched matmuls as in BatchedMuon.
- AdamW is elementwise, so its parameters (the tied embedding, ~230M at 1B, and the
  RMSNorm gains) are laid end to end and cut into world_size equal pieces, through the
  middle of a parameter where needed.

Every parameter and its gradient live in one of two flat buffers (Muon, AdamW), laid
out rank by rank: param.data and param.grad are views into them, so the collectives
run in place on two large buffers, with no copies in or out. world_size equal parts is
what reduce-scatter and all-gather need, so the Muon buffer pads each rank's part to
the largest one's size.

state_dict() and load_state_dict() use CombinedOptimizer's format, the full state of
every parameter, so checkpoints move between this and DDP's optimizer. state_dict() is
a collective (it gathers the shards), so every rank must call it.

Needs NCCL (CUDA): gloo has no in-place reduce-scatter with averaging. Without DDP, the
ranks' models start equal because this broadcasts rank 0's weights, as DDP does
"""

from collections.abc import Callable
from typing import Any, NamedTuple, cast, overload

import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim._muon import _adjust_lr
from torch.optim.adam import adam

from .muon import BatchedMuon, orthogonalize
from .optimizer import CombinedOptimizer

# Offsets in the flat buffers are multiples of this many elements (512 bytes in fp32),
# so every view starts as aligned as a fresh allocation, which compiled kernels assume
ALIGN = 128


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


# The elementwise Muon parts on a whole [n, A, B] stack, the same math as muon.py's
# _momentum_updates and _apply_updates on its matrices; compiled into a few fused
# kernels unless compile is off


def _momentum_stack(
    grads: Tensor, buffers: Tensor, momentum: float, nesterov: bool
) -> Tensor:
    buffers.lerp_(grads, 1 - momentum)
    updates = grads.lerp(buffers, momentum) if nesterov else buffers
    return updates.to(torch.bfloat16)


def _apply_stack(
    params: Tensor, updates: Tensor, decay: Tensor, step_size: Tensor
) -> None:
    params.mul_(decay).sub_(updates.to(params.dtype) * step_size)


_fused_momentum_stack = torch.compile(_momentum_stack, dynamic=False, fullgraph=True)
_fused_apply_stack = torch.compile(_apply_stack, dynamic=False, fullgraph=True)


class _MuonStack(NamedTuple):
    """This rank's Muon matrices of one shape, contiguous in the flat buffers"""

    group_index: int
    params: list[nn.Parameter]
    weights: Tensor  # [n, A, B] view into the Muon weight buffer
    grads: Tensor  # [n, A, B] view into the Muon gradient buffer
    momentum: Tensor  # [n, A, B] view into this rank's momentum shard


class _AdamWPiece(NamedTuple):
    """
    The part of one AdamW parameter inside this rank's share, as flat views: elements
    [start, end) of the flattened parameter
    """

    group_index: int
    param: nn.Parameter
    start: int
    end: int
    weights: Tensor
    grads: Tensor
    exp_avg: Tensor
    exp_avg_sq: Tensor
    step: Tensor


class ShardedMuonAdamW(CombinedOptimizer):
    """
    CombinedOptimizer([muon, adamw]) split across ranks; see the module docstring.
    muon and adamw are built as for DDP (build_muon_adamw) and hold the param groups,
    hyperparameters and checkpoint format; their own step() is never called.
    params is the model's trainable parameters in the order the trainer lists them, the
    order gradient_norms() returns.

    Call order every step: zero_grad(), backward, reduce_gradients(), then scale
    local_gradients() in place (clipping, using gradient_norms()), then step()
    """

    def __init__(
        self, muon: BatchedMuon, adamw: AdamW, params: list[nn.Parameter]
    ) -> None:
        super().__init__([muon, adamw])
        if not torch.distributed.is_initialized():
            raise ValueError("ShardedMuonAdamW needs torch.distributed")
        self.rank = torch.distributed.get_rank()
        self.world_size = torch.distributed.get_world_size()
        self.compile = muon.compile
        device = params[0].device
        if device.type != "cuda":
            raise ValueError("ShardedMuonAdamW needs CUDA (NCCL)")

        muon_params = [p for group in muon.param_groups for p in group["params"]]
        adamw_params = [p for group in adamw.param_groups for p in group["params"]]
        if {id(p) for p in muon_params + adamw_params} != {id(p) for p in params}:
            raise ValueError("muon and adamw must cover exactly the given parameters")
        self.params = params

        self._build_muon(muon, device)
        self._build_adamw(adamw, device)

        # Rank 0's initial weights on every rank, as DDP's constructor does
        for buffer in (self.muon_weights, self.adamw_weights):
            torch.distributed.broadcast(buffer, src=0)

        # Where each local gradient norm goes in gradient_norms()'s result
        position = {id(p): i for i, p in enumerate(params)}
        norm_index = [position[id(p)] for stack in self.stacks for p in stack.params]
        norm_index += [position[id(piece.param)] for piece in self.pieces]
        self._norm_index = torch.tensor(norm_index, dtype=torch.long, device=device)
        # The gradient views, to catch anything that replaces them (zero_grad with
        # set_to_none, a fresh optimizer): autograd would then write elsewhere
        self._grad_views = [(p, p.grad) for p in params]

    # Layout

    def _build_muon(self, muon: BatchedMuon, device: torch.device) -> None:
        """
        Assign every Muon matrix to a rank and lay the matrices out rank by rank, each
        rank's grouped into stacks of one (param group, shape)
        """
        entries = [
            (group_index, param)
            for group_index, group in enumerate(muon.param_groups)
            for param in group["params"]
        ]
        # Largest first, each to the least loaded rank (ties: lowest rank), the classic
        # greedy for balancing; Python's sort is stable, so model order breaks ties
        loads = [0] * self.world_size
        owned: list[list[tuple[int, nn.Parameter]]] = [
            [] for _ in range(self.world_size)
        ]
        for group_index, param in sorted(entries, key=lambda entry: -entry[1].numel()):
            rank = loads.index(min(loads))
            owned[rank].append((group_index, param))
            loads[rank] += param.numel()

        # Each rank's matrices sorted into stacks, then the stacks' sizes, each rounded
        # up to ALIGN so every stack starts aligned
        stacks_by_rank = []
        for entries_of_rank in owned:
            stacks: dict[tuple[int, torch.Size], list[nn.Parameter]] = {}
            for group_index, param in entries_of_rank:
                stacks.setdefault((group_index, param.shape), []).append(param)
            stacks_by_rank.append(stacks)
        part_sizes = [
            sum(_round_up(len(ps) * ps[0].numel(), ALIGN) for ps in stacks.values())
            for stacks in stacks_by_rank
        ]
        # Equal parts, as the collectives need; at least ALIGN so no part is empty
        self.muon_part = max(ALIGN, max(part_sizes))

        size = self.muon_part * self.world_size
        self.muon_weights = torch.zeros(size, dtype=torch.float32, device=device)
        self.muon_grads = torch.zeros(size, dtype=torch.float32, device=device)
        # This rank's momentum, laid out as its part of the buffers
        self.muon_momentum = torch.zeros(
            self.muon_part, dtype=torch.float32, device=device
        )
        # Where each Muon parameter sits in the flat buffers, for gathering the state
        self.muon_offsets: dict[int, int] = {}

        self.stacks: list[_MuonStack] = []
        for rank, stacks in enumerate(stacks_by_rank):
            offset = rank * self.muon_part
            for (group_index, shape), stack_params in stacks.items():
                count = len(stack_params)
                numel = count * stack_params[0].numel()
                weights = self.muon_weights[offset : offset + numel].view(count, *shape)
                grads = self.muon_grads[offset : offset + numel].view(count, *shape)
                for index, param in enumerate(stack_params):
                    self._adopt(param, weights[index], grads[index])
                    self.muon_offsets[id(param)] = offset + index * param.numel()
                if rank == self.rank:
                    local = offset - rank * self.muon_part
                    momentum = self.muon_momentum[local : local + numel].view(
                        count, *shape
                    )
                    self.stacks.append(
                        _MuonStack(group_index, stack_params, weights, grads, momentum)
                    )
                offset += _round_up(numel, ALIGN)

    def _build_adamw(self, adamw: AdamW, device: torch.device) -> None:
        """
        Lay the AdamW parameters end to end and cut them into world_size equal parts
        """
        layout: list[tuple[int, nn.Parameter, int]] = []
        offset = 0
        for group_index, group in enumerate(adamw.param_groups):
            for param in group["params"]:
                layout.append((group_index, param, offset))
                offset += _round_up(param.numel(), ALIGN)
        self.adamw_part = _round_up(-(-offset // self.world_size), ALIGN)

        size = self.adamw_part * self.world_size
        self.adamw_weights = torch.zeros(size, dtype=torch.float32, device=device)
        self.adamw_grads = torch.zeros(size, dtype=torch.float32, device=device)
        self.adamw_exp_avg = torch.zeros(
            self.adamw_part, dtype=torch.float32, device=device
        )
        self.adamw_exp_avg_sq = torch.zeros_like(self.adamw_exp_avg)
        self.adamw_offsets = {id(param): offset for _, param, offset in layout}

        part_start = self.rank * self.adamw_part
        part_end = part_start + self.adamw_part
        self.pieces: list[_AdamWPiece] = []
        for group_index, param, offset in layout:
            numel = param.numel()
            weights = self.adamw_weights[offset : offset + numel]
            grads = self.adamw_grads[offset : offset + numel]
            self._adopt(param, weights.view(param.shape), grads.view(param.shape))

            start, end = max(offset, part_start), min(offset + numel, part_end)
            if start >= end:
                continue
            local = slice(start - part_start, end - part_start)
            self.pieces.append(
                _AdamWPiece(
                    group_index,
                    param,
                    start - offset,
                    end - offset,
                    self.adamw_weights[start:end],
                    self.adamw_grads[start:end],
                    self.adamw_exp_avg[local],
                    self.adamw_exp_avg_sq[local],
                    # As fused AdamW keeps it: a float32 scalar on the device
                    torch.zeros((), dtype=torch.float32, device=device),
                )
            )
        # Steps taken, the same for every AdamW parameter; for the checkpoint
        self.adamw_steps = 0

    @staticmethod
    @torch.no_grad()
    def _adopt(param: nn.Parameter, weights: Tensor, grads: Tensor) -> None:
        """Move param's values into its view of the weight buffer, its grad onto grads"""
        weights.copy_(param.data)
        param.data = weights
        param.grad = grads

    # The training step

    def zero_grad(self, set_to_none: bool = True) -> None:
        # The gradients must stay views into the buffers, so they are zeroed, never None
        self.muon_grads.zero_()
        self.adamw_grads.zero_()

    @torch.no_grad()
    def reduce_gradients(self) -> None:
        """
        Average the gradients over the ranks into each rank's own part, in place. The
        rest of the buffers keeps this rank's unreduced gradients, which nothing reads
        """
        for param, grads in self._grad_views:
            if param.grad is not grads:
                raise RuntimeError(
                    "a gradient is no longer its view into the gradient buffer (set to "
                    "None or replaced?), so it would be missing from the reduction"
                )
        for buffer, part in (
            (self.adamw_grads, self.adamw_part),
            (self.muon_grads, self.muon_part),
        ):
            torch.distributed.reduce_scatter_tensor(
                buffer[self.rank * part : (self.rank + 1) * part],
                buffer,
                op=torch.distributed.ReduceOp.AVG,
            )

    def local_gradients(self) -> list[Tensor]:
        """This rank's reduced gradients, to scale (normalize, clip) in place"""
        return [stack.grads for stack in self.stacks] + [p.grads for p in self.pieces]

    @torch.no_grad()
    def gradient_norms(self) -> Tensor:
        """
        Every parameter's gradient norm, in the order of params, after
        reduce_gradients(). Each rank has the squared norms of its own matrices and
        pieces; one small all-reduce sums them
        """
        squares = []
        if self.stacks:
            squares += [
                torch.linalg.vector_norm(stack.grads, dim=(1, 2), dtype=torch.float32)
                for stack in self.stacks
            ]
        if self.pieces:
            squares.append(
                torch.stack(
                    torch._foreach_norm(
                        [piece.grads for piece in self.pieces], dtype=torch.float32
                    )
                )
            )
        totals = torch.zeros(
            len(self.params), dtype=torch.float32, device=self._norm_index.device
        )
        if squares:
            totals.index_add_(0, self._norm_index, torch.cat(squares).square())
        torch.distributed.all_reduce(totals)
        return totals.sqrt()

    # Same overloads as Optimizer.step, though closures aren't supported
    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        if closure is not None:
            raise ValueError("ShardedMuonAdamW does not support closures")
        muon, adamw = cast(tuple[BatchedMuon, AdamW], tuple(self.optimizers))

        # AdamW first, so the all-gather of its weights (mostly the embedding) runs on
        # NCCL's stream while Newton-Schulz runs on the compute stream
        self.adamw_steps += 1
        for group_index, group in enumerate(adamw.param_groups):
            pieces = [p for p in self.pieces if p.group_index == group_index]
            if not pieces:
                continue
            beta1, beta2 = group["betas"]
            adam(
                [p.weights for p in pieces],
                [p.grads for p in pieces],
                [p.exp_avg for p in pieces],
                [p.exp_avg_sq for p in pieces],
                [],
                [p.step for p in pieces],
                amsgrad=False,
                has_complex=False,
                beta1=beta1,
                beta2=beta2,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                maximize=group["maximize"],
                foreach=group["foreach"],
                capturable=group["capturable"],
                differentiable=False,
                fused=group["fused"],
                decoupled_weight_decay=True,
            )
        adamw_gather = self._all_gather(self.adamw_weights, self.adamw_part)

        momentum_stack = _fused_momentum_stack if self.compile else _momentum_stack
        apply_stack = _fused_apply_stack if self.compile else _apply_stack
        for stack in self.stacks:
            group = muon.param_groups[stack.group_index]
            updates = momentum_stack(
                stack.grads, stack.momentum, group["momentum"], group["nesterov"]
            )
            orthogonal = orthogonalize(
                updates, group["ns_coefficients"], group["ns_steps"], group["eps"]
            )
            lr = group["lr"]
            decay, step_size = (
                torch.full((), value, device=updates.device)
                for value in (
                    1 - lr * group["weight_decay"],
                    _adjust_lr(
                        lr, group["adjust_lr_fn"], torch.Size(stack.weights.shape[1:])
                    ),
                )
            )
            apply_stack(stack.weights, orthogonal, decay, step_size)
        muon_gather = self._all_gather(self.muon_weights, self.muon_part)

        # The compute stream waits for both; the host goes on
        adamw_gather.wait()
        muon_gather.wait()
        return None

    def _all_gather(self, buffer: Tensor, part: int) -> torch.distributed.Work:
        """Every rank's part of buffer onto every rank, in place"""
        work = torch.distributed.all_gather_into_tensor(
            buffer,
            buffer[self.rank * part : (self.rank + 1) * part],
            async_op=True,
        )
        assert work is not None
        return work

    # Checkpoints, in CombinedOptimizer's format

    @torch.no_grad()
    def state_dict(self) -> dict[str, Any]:
        """
        The full state of every parameter, as CombinedOptimizer([muon, adamw]) would
        hold it. A collective: every rank must call it, and every rank gets the result
        """
        muon, adamw = cast(tuple[BatchedMuon, AdamW], tuple(self.optimizers))
        momentum = self._gather_shards(self.muon_momentum)
        exp_avg = self._gather_shards(self.adamw_exp_avg)
        exp_avg_sq = self._gather_shards(self.adamw_exp_avg_sq)

        for group in muon.param_groups:
            for param in group["params"]:
                offset = self.muon_offsets[id(param)]
                muon.state[param] = {
                    "momentum_buffer": momentum[offset : offset + param.numel()].view(
                        param.shape
                    )
                }
        for group in adamw.param_groups:
            for param in group["params"]:
                offset = self.adamw_offsets[id(param)]
                adamw.state[param] = {
                    "step": torch.tensor(
                        float(self.adamw_steps),
                        dtype=torch.float32,
                        device=param.device,
                    ),
                    "exp_avg": exp_avg[offset : offset + param.numel()].view(
                        param.shape
                    ),
                    "exp_avg_sq": exp_avg_sq[offset : offset + param.numel()].view(
                        param.shape
                    ),
                }
        state = super().state_dict()
        # The packed state keeps these per-parameter dicts; the optimizers themselves
        # go back to holding none
        muon.state.clear()
        adamw.state.clear()
        return state

    def _gather_shards(self, shard: Tensor) -> Tensor:
        full = shard.new_empty(shard.numel() * self.world_size)
        torch.distributed.all_gather_into_tensor(full, shard)
        return full

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """
        Takes a full state (state_dict()'s, or a DDP run's), keeping this rank's share
        """
        # Loads into muon.state and adamw.state on the parameters' device, and points
        # param_groups at the loaded groups
        super().load_state_dict(state_dict)
        muon, adamw = cast(tuple[BatchedMuon, AdamW], tuple(self.optimizers))

        self.muon_momentum.zero_()
        for stack in self.stacks:
            for index, param in enumerate(stack.params):
                state = muon.state.get(param, {})
                if "momentum_buffer" in state:
                    stack.momentum[index].copy_(state["momentum_buffer"])

        self.adamw_exp_avg.zero_()
        self.adamw_exp_avg_sq.zero_()
        steps = {
            float(state["step"]) for state in adamw.state.values() if "step" in state
        }
        if len(steps) > 1:
            raise ValueError(f"AdamW parameters at different steps: {sorted(steps)}")
        self.adamw_steps = int(steps.pop()) if steps else 0
        for piece in self.pieces:
            state = adamw.state.get(piece.param, {})
            if "exp_avg" in state:
                piece.exp_avg.copy_(state["exp_avg"].flatten()[piece.start : piece.end])
                piece.exp_avg_sq.copy_(
                    state["exp_avg_sq"].flatten()[piece.start : piece.end]
                )
            piece.step.fill_(self.adamw_steps)

        muon.state.clear()
        adamw.state.clear()
