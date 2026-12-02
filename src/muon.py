"""
torch.optim.Muon's update, computed faster: batched across same-shape matrices and,
with several ranks, split between them.

torch.optim.Muon orthogonalizes one matrix at a time, a Python loop of small matmuls
(5 Newton-Schulz iterations of 3 matmuls each, for every weight matrix). Each rank also
repeats the whole loop, though DDP has given every rank the same gradients. On a GB200
its step took ~52 ms at 1B: a few % of a step on one GPU, but 10-20% once 4 GPUs share
the micro batches, since every GPU still runs all of it. BatchedMuon's took ~31 ms on
one GPU and ~14 ms on each of 4.

BatchedMuon keeps the math, the hyperparameters and the state of torch.optim.Muon (so
checkpoints load either way) and changes how it is computed:

- Matrices of the same shape (one per layer for each of q, k, v, o, gate, up, down)
  are stacked and orthogonalized together with batched matmuls: a few large kernels
  instead of hundreds of small ones.
- With world_size ranks, each rank orthogonalizes only its 1 / world_size of every
  stack, and an all-gather hands every rank the rest, overlapping the next stack's
  Newton-Schulz. The momentum and the weight update stay on every rank: they are
  elementwise (and fused, see below), and keep every rank's copy of the weights
  identical, as DDP expects.

Newton-Schulz runs in bf16 as in torch.optim.Muon. A batched matmul may sum in another
order than a single one, so updates can differ from torch.optim.Muon's in the last bf16
bit, no more than two runs of the same matmul on different GPUs do.
"""

from collections import defaultdict
from collections.abc import Callable
from typing import Any, NamedTuple, cast, overload

import torch
from torch import Tensor
from torch.optim import Muon

# Muon's per-shape lr scaling (spectral_unclamped: sqrt(fan_out / fan_in)), shared with
# torch.optim.Muon so the two can't drift apart
from torch.optim._muon import _adjust_lr
from torch.optim.optimizer import ParamsT


def orthogonalize(
    updates: Tensor, coefficients: tuple[float, float, float], steps: int, eps: float
) -> Tensor:
    """
    torch.optim.Muon's _zeropower_via_newtonschulz on a stack of matrices [k, A, B]:
    the quintic Newton-Schulz iteration approximating U V^T of each matrix's SVD
    U S V^T, in bf16. It works on the wide orientation (A <= B), where the Gram matrix
    X X^T is the smaller A x A
    """
    a, b, c = coefficients
    x = updates.to(torch.bfloat16)
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT

    # Frobenius norm >= spectral norm, so this bounds every singular value by 1
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    for _ in range(steps):
        gram = x @ x.mT
        # b * G + c * G @ G, then a * X + (that) @ X
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, gram_update, x, beta=a)

    return x.mT if tall else x


# The elementwise parts of the step. On CUDA each is compiled into a few fused kernels
# (unless BatchedMuon's compile is off):
# run as separate foreach ops they read and wrote every fp32 weight, gradient and
# momentum buffer about 16 times per step (momentum, lookahead, stack, casts, decay,
# update); fused it is about 6. Each is called once per parameter shape, so it compiles
# once per shape. The lr-dependent factors go in as 0-dim tensors: dynamo would bake a
# Python float into the graph and recompile whenever the scheduler changed it


def _momentum_updates(
    grads: list[Tensor], buffers: list[Tensor], momentum: float, nesterov: bool
) -> Tensor:
    """
    buf = momentum * buf + (1 - momentum) * grad, in place, then each matrix's update:
    the nesterov lookahead momentum * buf + (1 - momentum) * grad, or buf itself.
    Returned stacked [k, A, B] in bf16, the dtype Newton-Schulz runs in
    """
    updates = []
    for grad, buffer in zip(grads, buffers, strict=True):
        buffer.lerp_(grad, 1 - momentum)
        updates.append(grad.lerp(buffer, momentum) if nesterov else buffer)
    return torch.stack(updates).to(torch.bfloat16)


def _apply_updates(
    params: list[Tensor], updates: Tensor, decay: Tensor, step_size: Tensor
) -> None:
    """param = decay * param - step_size * update, in place, for each matrix"""
    for param, update in zip(params, updates.unbind(), strict=True):
        param.mul_(decay).sub_(update.to(param.dtype) * step_size)


_fused_momentum_updates = torch.compile(
    _momentum_updates, dynamic=False, fullgraph=True
)
_fused_apply_updates = torch.compile(_apply_updates, dynamic=False, fullgraph=True)


class _PendingUpdate(NamedTuple):
    params: list[Tensor]
    # [k (padded to a multiple of world_size), A, B] orthogonalized updates, bf16
    orthogonal: Tensor
    # The all-gather still filling orthogonal, None on a single rank
    gather: torch.distributed.Work | None
    decay: Tensor
    step_size: Tensor


class BatchedMuon(Muon):
    """
    torch.optim.Muon with the step computed in batches and split across ranks (see the
    module docstring). Takes the same arguments; only plain (non-complex) 2D
    parameters are supported, as torch.optim.Muon itself requires.

    Every rank must call step() with the same gradients, as after DDP's all-reduce:
    each rank only orthogonalizes its share and takes the rest from the others.

    compile=False runs the elementwise parts eagerly, as on CPU, for runs that turn
    torch.compile off. Only CUDA runs split the work across ranks; a CPU run with
    several ranks (gloo, debugging) has each rank orthogonalize everything
    """

    def __init__(self, params: ParamsT, *, compile: bool = True, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(params, **kwargs)
        self.compile = compile

    # Same overloads as Optimizer.step, though closures aren't supported
    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        if closure is not None:
            raise ValueError("BatchedMuon does not support closures")

        # The first parameter of any group: one group may be empty (all its matrices
        # frozen) while another still has some
        first = next(
            (param for group in self.param_groups for param in group["params"]), None
        )
        if first is None:
            return None
        on_cuda = first.is_cuda
        fused = self.compile and on_cuda
        momentum_updates = _fused_momentum_updates if fused else _momentum_updates
        apply_updates = _fused_apply_updates if fused else _apply_updates
        split = on_cuda and torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if split else 0
        world_size = torch.distributed.get_world_size() if split else 1

        # Updates whose all-gather is still in flight, applied once every shape's
        # Newton-Schulz has been queued: the all-gather of one shape then runs on
        # NCCL's stream while the next shape's Newton-Schulz runs on the compute stream
        pending: list[_PendingUpdate] = []
        for group in self.param_groups:
            by_shape: dict[torch.Size, list[Tensor]] = defaultdict(list)
            for param in group["params"]:
                if param.grad is not None:
                    by_shape[param.shape].append(param)

            lr = group["lr"]
            for shape, params in by_shape.items():
                updates = momentum_updates(
                    # Only parameters with a gradient were grouped
                    cast(list[Tensor], [param.grad for param in params]),
                    [self._momentum_buffer(param) for param in params],
                    group["momentum"],
                    group["nesterov"],
                )
                orthogonal, gather = self._orthogonalize_shared(
                    updates, group, rank, world_size
                )
                # Decoupled weight decay at the unscaled lr, the update at the lr scaled
                # for the shape, as torch.optim.Muon. torch.full writes the value from a
                # kernel argument, with no host-to-device copy
                decay, step_size = (
                    torch.full((), value, device=updates.device)
                    for value in (
                        1 - lr * group["weight_decay"],
                        _adjust_lr(lr, group["adjust_lr_fn"], shape),
                    )
                )
                pending.append(
                    _PendingUpdate(params, orthogonal, gather, decay, step_size)
                )

        for update in pending:
            if update.gather is not None:
                # Makes the compute stream wait for the all-gather; the host goes on
                update.gather.wait()
            apply_updates(
                update.params,
                update.orthogonal[: len(update.params)],
                update.decay,
                update.step_size,
            )
        return None

    def _momentum_buffer(self, param: Tensor) -> Tensor:
        state = self.state[param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(
                param, memory_format=torch.preserve_format
            )
        return state["momentum_buffer"]

    def _orthogonalize_shared(
        self, stack: Tensor, group: dict, rank: int, world_size: int
    ) -> tuple[Tensor, torch.distributed.Work | None]:
        """
        Orthogonalize a stack [k, A, B], each rank taking ceil(k / world_size) of its
        matrices. The stack is padded with zeros to a multiple of world_size so every
        rank's share has the same shape, as all_gather_into_tensor needs; a zero matrix
        stays zero (its norm is clamped to eps), and only the first k are used.

        Returns the orthogonalized stack (padded) and the all-gather filling it, still
        running: wait() on it before reading the stack. None on a single rank
        """
        arguments = (group["ns_coefficients"], group["ns_steps"], group["eps"])
        if world_size == 1:
            return orthogonalize(stack, *arguments), None

        count = stack.size(0)
        share = -(-count // world_size)
        padded = torch.nn.functional.pad(
            stack, (0, 0, 0, 0, 0, share * world_size - count)
        )
        mine = orthogonalize(padded[rank * share : (rank + 1) * share], *arguments)

        gathered = mine.new_empty((share * world_size, *mine.shape[1:]))
        gather = torch.distributed.all_gather_into_tensor(
            gathered, mine.contiguous(), async_op=True
        )
        return gathered, gather
