"""
The mixture-of-experts feed-forward block shared by every Lab 8 MoE experiment.

A MoE layer replaces a decoder layer's dense SwiGLU MLP:

    y = sum_s weight[t, s] * expert[index[t, s]](x_t)  +  shared_experts(x_t)

The pipeline has three parts, and experiments change only the first:

1. A Router turns each token's hidden state into a Routing: for every token, S slots
   of (expert index, combine weight). Scoring, selection, balancing and any state
   they keep live in the router. Routers are registered by name (register_router), and
   the config names the one to build, so an experiment adds a router class instead of
   editing this file.
2. Dispatch sorts the N * S (token, expert) slots by expert, and every routed expert's
   SwiGLU runs on its contiguous run of rows in one grouped matmul per projection.
3. Combine puts the rows back in token order and sums each token's slots, weighted.

Routed experts are kept as separate nn.Linear modules (mlp.experts.<e>.gate_proj, as in
HF's DeepSeek and Qwen MoE models), and stacked into an [E, out, in] tensor at each
forward. Under bf16 autocast a dense nn.Linear casts its fp32 weight to bf16 on every
forward anyway, and compiled, the stack fuses into that same cast. Keeping them as
2D matrices leaves Muon (one orthogonalization per expert matrix), the muP init and
the parameter stats working as they do for dense layers.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


class MoEConfig(Protocol):
    """The fields of ScalingLlamaConfig a MoE layer reads"""

    hidden_size: int
    num_experts: int
    num_experts_per_tok: int
    num_shared_experts: int
    moe_intermediate_size: int
    router: str
    router_options: dict[str, Any]


@dataclass
class Routing:
    """
    A router's decision for N tokens, in S slots per token.

    expert_index: [N, S] int64, an expert in [0, num_experts) or -1 for an empty slot,
        which runs no expert and adds nothing. A top-k router fills every slot
        (S = k); routers with a varying number of experts per token use S as the
        maximum and leave the rest empty, so every shape stays static under compile.
    weight: [N, S], the factor each slot's expert output is multiplied by. Gradients
        flow through it into the router; an empty slot's weight is ignored.
    aux_loss: an optional scalar added to the training loss, already multiplied by its
        coefficient, as a mean over these N tokens (e.g. a load balancing loss). See
        attach_aux_loss for how it reaches the gradients.
    """

    expert_index: Tensor
    weight: Tensor
    aux_loss: Tensor | None = None


class Router(nn.Module):
    """
    Base class of every router. Subclasses implement forward and register themselves
    with @register_router("name"); the model builds the one config.router names, with
    config.router_options as keyword arguments.

    forward gets the flattened hidden states [N, d] (after the layer's
    post-attention RMSNorm) and the token ids [N] they belong to, in the same order
    (None only when a block is called outside the model), and returns a Routing.
    layer_idx says which decoder layer the router is in, for routers that treat layers
    differently (e.g. hash routing in the first few layers only).

    Routers that keep non-gradient state (a balancing bias, centroids, ...) hold it in
    buffers, so it is checkpointed with the model, and update it in
    after_optimizer_step, which the trainer calls on every rank once per step after
    optimizer.step(). Statistics gathered over the micro batches of a step are per rank:
    all-reduce them there before using them, so every rank's copy stays identical.

    Evals run the model in eval mode (self.training is False) under no_grad. A router
    that behaves differently at inference (e.g. expert choice, which can't see the
    future tokens there) checks self.training; one that gathers training statistics
    does so only when self.training, so eval tokens never leak into them.

    A router's parameters train with the default rule (Muon for its matrices). To put
    one on AdamW instead, call src.param_overrides.use_adamw on it in __init__.
    """

    def __init__(self, config: MoEConfig, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.layer_idx = layer_idx

    def forward(self, hidden: Tensor, input_ids: Tensor | None) -> Routing:
        raise NotImplementedError

    def after_optimizer_step(self) -> None:
        """Update non-gradient state after the optimizer step; nothing by default"""


RouterFactory = Callable[..., Router]
ROUTERS: dict[str, RouterFactory] = {}


def register_router(name: str) -> Callable[[RouterFactory], RouterFactory]:
    def register(factory: RouterFactory) -> RouterFactory:
        if name in ROUTERS:
            raise ValueError(f"router {name!r} is already registered")
        ROUTERS[name] = factory
        return factory

    return register


def build_router(config: MoEConfig, layer_idx: int) -> Router:
    if config.router not in ROUTERS:
        raise ValueError(
            f"unknown router {config.router!r}, registered: {sorted(ROUTERS)}"
        )
    return ROUTERS[config.router](config, layer_idx, **config.router_options)


@register_router("softmax_topk")
class SoftmaxTopKRouter(Router):
    """
    A plain reference router for tests and debug runs, not one of the experiments:
    a linear score per expert, the top-k by score, and a softmax over those k scores
    as the weights (Mixtral's gating). No load balancing.
    """

    def __init__(self, config: MoEConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

    def forward(self, hidden: Tensor, input_ids: Tensor | None) -> Routing:
        # Scores in fp32: under autocast the matmul gives bf16, and the softmax and the
        # ordering of nearly tied experts are worth the precision
        scores = self.gate(hidden).float()
        top_scores, expert_index = scores.topk(self.num_experts_per_tok, dim=-1)
        return Routing(expert_index, top_scores.softmax(dim=-1))


class SwiGLU(nn.Module):
    """One SwiGLU expert, down(silu(gate(x)) * up(x)), with LlamaMLP's parameter names"""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _AttachAuxLoss(torch.autograd.Function):
    """
    Identity on output in forward; in backward, also sends gradient `scale` into
    aux_loss, as if scale * aux_loss had been added to the loss (Megatron's
    MoEAuxLossAutoScaler)
    """

    @staticmethod
    def forward(
        ctx: Any,  # noqa: ANN401
        output: Tensor,
        aux_loss: Tensor,
        scale: float,
    ) -> Tensor:
        ctx.save_for_backward(aux_loss)
        ctx.scale = scale
        return output

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None]:  # noqa: ANN401
        (aux_loss,) = ctx.saved_tensors
        return grad_outputs[0], torch.full_like(aux_loss, ctx.scale), None


def attach_aux_loss(output: Tensor, aux_loss: Tensor, num_tokens: int) -> Tensor:
    """
    Make the backward pass through output also add aux_loss's gradient, without
    returning aux_loss through the model.

    The trainer backpropagates the micro batch's summed token loss, and later divides
    every gradient by the global number of loss tokens. aux_loss is a mean over this
    micro batch's num_tokens tokens, so it enters the sum with weight num_tokens: after
    the division, the step's gradient is that of the token-weighted mean of aux_loss
    over all micro batches and ranks, on the same per-token scale as the LM loss.
    (Its tokens are the input tokens, which the loss tokens only differ from by the
    few positions without a label.)
    """
    return _AttachAuxLoss.apply(output, aux_loss, float(num_tokens))


def grouped_linear(x: Tensor, weights: list[Tensor], offsets: Tensor) -> Tensor:
    """
    Rows of x sorted by expert, each through its own expert's weight: row i, in the run
    offsets[e - 1] <= i < offsets[e], gives x[i] @ weights[e].T. Rows past offsets[-1]
    belong to no expert and come back as garbage (uninitialized memory), forward and
    backward; the caller masks them out.

    weights are nn.Linear weights [out, in]. torch._grouped_mm takes [E, in, out], and
    the transpose is a view it reads as column-major, with no copy. Autocast doesn't
    cover _grouped_mm, so the cast to its dtype happens here, as F.linear's would
    """
    stacked = torch.stack(weights).transpose(1, 2)
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        x, stacked = x.to(dtype), stacked.to(dtype)
    return torch._grouped_mm(x, stacked, offs=offsets)


class MoEFeedForward(nn.Module):
    """
    The MoE block that replaces LlamaMLP in a decoder layer: [B, T, d] -> [B, T, d].
    Holds the router, the routed experts and, if configured, the shared experts: one
    SwiGLU of num_shared_experts * moe_intermediate_size that every token goes through,
    as in DeepSeekMoE
    """

    def __init__(self, config: MoEConfig, layer_idx: int) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.layer_idx = layer_idx
        self.router = build_router(config, layer_idx)
        self.experts = nn.ModuleList(
            SwiGLU(config.hidden_size, config.moe_intermediate_size)
            for _ in range(config.num_experts)
        )
        self.shared_experts = (
            SwiGLU(
                config.hidden_size,
                config.num_shared_experts * config.moe_intermediate_size,
            )
            if config.num_shared_experts > 0
            else None
        )
        # Training-time load since the last log, for RoutingStats: [E] routed slots per
        # expert, then the number of tokens routed. Per rank, summed over the micro
        # batches; not checkpointed (a diagnostic, not state)
        self.routing_counts = nn.Buffer(
            torch.zeros(config.num_experts + 1), persistent=False
        )

    def forward(self, hidden: Tensor, input_ids: Tensor | None = None) -> Tensor:
        """[B, T, d] hidden states and their [B, T] token ids -> [B, T, d]"""
        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-1])
        num_tokens = flat.shape[0]
        flat_ids = input_ids.reshape(-1) if input_ids is not None else None

        routing = self.router(flat, flat_ids)
        output, load = self.routed_experts(flat, routing.expert_index, routing.weight)
        if self.training:
            self.routing_counts[: self.num_experts] += load
            self.routing_counts[self.num_experts] += num_tokens
        if self.shared_experts is not None:
            output = output + self.shared_experts(flat)
        if routing.aux_loss is not None and torch.is_grad_enabled():
            output = attach_aux_loss(output, routing.aux_loss, num_tokens)
        return output.reshape(shape)

    def routed_experts(
        self, flat: Tensor, expert_index: Tensor, weight: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        sum over slots s of weight[t, s] * expert[expert_index[t, s]](flat[t]), with
        empty slots (-1) adding nothing: [N, d] -> [N, d]. Also returns how many slots
        each expert got, [E] int64
        """
        num_tokens, slots = expert_index.shape
        num_experts = self.num_experts

        # Empty slots sort after every expert, as group num_experts, which no matmul
        # covers. A stable sort keeps each expert's rows in token order
        flat_index = expert_index.reshape(-1)
        valid = flat_index >= 0
        group = torch.where(valid, flat_index, num_experts)
        order = torch.argsort(group, stable=True)
        # Rows per expert. scatter_add into a fixed-size tensor, not bincount, whose
        # output size depends on the data and would break the compiled graph
        counts = torch.zeros(num_experts + 1, dtype=torch.int64, device=flat.device)
        counts.scatter_add_(0, group, torch.ones_like(group))
        offsets = counts[:num_experts].cumsum(0).to(torch.int32)

        # Dispatch: row i of the sorted slots is slot order[i], token order[i] // slots
        sorted_valid = valid[order].unsqueeze(-1)
        rows = flat[order // slots]
        # Empty slots' rows get no expert, and grouped_linear returns garbage for them,
        # in the input gradient too. torch.where, not a multiply by 0: garbage may be
        # NaN or inf, and NaN * 0 is NaN. This where masks the input gradient, the one
        # after the down projection masks the output
        rows = torch.where(sorted_valid, rows, 0.0)

        experts = [cast(SwiGLU, expert) for expert in self.experts]
        gate = grouped_linear(rows, [e.gate_proj.weight for e in experts], offsets)
        up = grouped_linear(rows, [e.up_proj.weight for e in experts], offsets)
        down = grouped_linear(
            F.silu(gate) * up, [e.down_proj.weight for e in experts], offsets
        )
        down = torch.where(sorted_valid, down, 0.0)

        # Combine: back to slot order (order is a permutation, so its inverse is a
        # gather too, whose backward has no colliding indices), then each token's
        # slots summed in fp32 with their weights
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        per_slot = down[inverse].reshape(num_tokens, slots, -1)
        slot_weight = torch.where(valid, weight.reshape(-1), 0.0).reshape(
            num_tokens, slots, 1
        )
        combined = (per_slot.float() * slot_weight.float()).sum(dim=1)
        return combined.to(down.dtype), counts[:num_experts]


class RoutingStats:
    """
    Per-layer load metrics of a model's MoE blocks, logged by the trainer on log steps,
    as ParameterStats logs the weights. Every rank calls collect() (an all-reduce), rank
    0 turns its values into metrics with to_metrics. Over the steps since the last log:

    moe/L03/max_vio            (max load - mean load) / mean load, the load being each
                               expert's routed slots (Wang et al. 2024, Loss-Free
                               Balancing's MaxVio over the interval): 0 is perfect
                               balance, 1 means the busiest expert got twice the mean
    moe/L03/experts_per_token  routed slots filled per token, k for a top-k router
    moe/max_vio, moe/experts_per_token   the means over layers
    """

    def __init__(self, blocks: list[MoEFeedForward]) -> None:
        self.blocks = blocks

    @classmethod
    def for_model(cls, model: nn.Module) -> RoutingStats | None:
        """None for a model without MoE blocks"""
        blocks = [m for m in model.modules() if isinstance(m, MoEFeedForward)]
        return cls(blocks) if blocks else None

    @torch.no_grad()
    def collect(self) -> Tensor:
        """
        The counts summed over all ranks, flattened, and every block's counts reset.
        A collective: every rank must call it
        """
        counts = torch.stack([block.routing_counts for block in self.blocks])
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts)
        for block in self.blocks:
            block.routing_counts.zero_()
        return counts.flatten()

    def num_values(self) -> int:
        return sum(block.routing_counts.numel() for block in self.blocks)

    def to_metrics(self, values: list[float]) -> dict[str, float]:
        """values is collect()'s result, read back to the CPU"""
        metrics: dict[str, float] = {}
        max_vios, per_token = [], []
        offset = 0
        for block in self.blocks:
            size = block.routing_counts.numel()
            load, tokens = values[offset : offset + size - 1], values[offset + size - 1]
            offset += size
            if tokens == 0:
                continue
            mean = sum(load) / len(load)
            max_vio = (max(load) - mean) / mean if mean > 0 else 0.0
            layer = f"moe/L{block.layer_idx:02d}"
            metrics[f"{layer}/max_vio"] = max_vio
            metrics[f"{layer}/experts_per_token"] = sum(load) / tokens
            max_vios.append(max_vio)
            per_token.append(sum(load) / tokens)
        if max_vios:
            metrics["moe/max_vio"] = sum(max_vios) / len(max_vios)
            metrics["moe/experts_per_token"] = sum(per_token) / len(per_token)
        return metrics
