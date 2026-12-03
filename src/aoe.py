"""
R2, Autonomy-of-Experts (AoE; Lv et al. 2025, arXiv 2501.13074): a MoE block with no
router. Every expert scores every token itself, by the norm of its own first projection.

Each routed expert is a SwiGLU whose gate projection is factorized low-rank:

    expert_e(x) = down_e( silu(x A_e B_e) * (x U_e) )

    A_e  gate_down  [d -> r]     the "router" half: every expert runs it on every token
    B_e  gate_proj  [r -> f]     run only for the tokens the expert takes
    U_e  up_proj    [d -> f]     as in B1
    D_e  down_proj  [f -> d]     as in B1

For N tokens, E experts and rank r:

    projected = x [A_1; ...; A_E]^T              [N, E * r], one dense matmul
    norms     = || projected.view(N, E, r) ||_2  [N, E] fp32, expert e's score of token t
    routing   = B1's pipeline on the norms        softmax over E (AoE's gate), top-k of
                                                  softmax + loss-free bias, the k
                                                  selected probabilities renormalized
                                                  (bias_on="logits": top-k of norms +
                                                  bias, softmax of the k norms; the
                                                  layer-0 collapse fix)
    expert e on token t reuses projected[t, e] for its gate: silu(projected[t, e] B_e)

Gradients reach A_e both through the expert's computation (the tokens it takes) and
through the norm (the combine weights), which is how an expert learns which tokens to
claim. B1's loss-free bias balances the load, on the softmax probabilities of the norms.

Per expert and layer this has d*r + r*f + 2*d*f weights, against B1's 3*d*f plus the
gate's d per expert; with f = 512 kept from B1, r = 64/128/256 gives 0.74/0.79/0.94 of
B1's routed expert weights. All E A_e are used by every token (Lab 8's "active"):
src/flops.active_parameters counts them, E * d * r per layer.
"""

from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from .moe import (
    LossFreeBiasRouter,
    MoEConfig,
    MoEFeedForward,
    Routing,
    attach_aux_loss,
    grouped_linear,
    register_router,
)


@register_router("autonomy_of_experts")
class AutonomyOfExpertsRouter(LossFreeBiasRouter):
    """
    B1's LossFreeBiasRouter with no gate: its input is not the hidden states but the
    [N, E] norms of the experts' low-rank projections, which AutonomyOfExpertsBlock
    computes and passes in their place. Those norms are its logits; the rest (score,
    select, combine_weights, count_load, update_bias) is B1's unchanged.

    Options (--router-options):
        rank: r, the experts' low-rank gate dimension (R2's tuned hyperparameter);
            required, since the model's shapes and muP base fan_ins depend on it
        score: AoE's gate is a softmax over the norms, so "softmax" by default
        bias_rate: the loss-free bias update speed, 1e-3 by default (B1's default)
        bias_on: where the loss-free bias enters the selection.
            "scores" (default; every run before the layer-0 fix): B1's
                index = topk(softmax(norms) + bias, k). The softmax is bounded in
                [0, 1], so once one expert's norm dominates (softmax one-hot), a bias
                spread of 1 outweighs every score: all tokens go to the bias's top k
                and their weights are renormalized ~e^-50 scores (R2's layer-0
                collapse)
            "logits": AoE's own selection (Lv et al. 2025, Algorithm 2), with the
                bias added where it selects, on the norms:
                    index  = topk(norms + bias, k)
                    weight = softmax(norms[index])
                The bias is in the norms' units and unbounded, so it can always
                outweigh a runaway norm; the weights never include the bias and are
                computed from the selected norms alone, so they never underflow
        aux_loss_coef: alpha of AoE's auxiliary balance loss (Lv et al. 2025, Eq. 6,
            alpha 0.01 in the paper), 0 by default (no aux loss, as every run before
            the layer-0 fix). Per micro batch and rank, as B0's:
                f_i = (slots routed to i) / (k N)       counts, no gradient
                P_i = mean over tokens of softmax(norms)[:, i]
                aux = aux_loss_coef * E * sum_i f_i P_i  (1 * coef at balance)
            The loss-free bias only changes which experts are selected; it never
            puts a gradient on the norms, so an expert whose A_e keeps growing stays
            in every token's top k however the bias moves (the 2.5B bias_on="logits"
            checks). The aux loss's gradient pushes an overloaded expert's norms down
    """

    def __init__(
        self,
        config: MoEConfig,
        layer_idx: int,
        rank: int,
        score: str = "softmax",
        bias_rate: float = 1e-3,
        bias_on: str = "scores",
        aux_loss_coef: float = 0.0,
    ) -> None:
        super().__init__(config, layer_idx, score=score, bias_rate=bias_rate)
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        if bias_on not in ("scores", "logits"):
            raise ValueError(f"bias_on must be 'scores' or 'logits', got {bias_on!r}")
        if bias_on == "logits" and score != "softmax":
            # The weights are softmax(norms[index]), AoE's; another score function
            # would only change Routing.scores, which is then a diagnostic
            raise ValueError("bias_on='logits' needs score='softmax'")
        if aux_loss_coef < 0:
            raise ValueError(f"aux_loss_coef must be >= 0, got {aux_loss_coef}")
        self.rank = rank
        self.bias_on = bias_on
        self.aux_loss_coef = aux_loss_coef
        # No linear gate: the experts score themselves
        del self.gate
        # Training-time diagnostic since the last log: [sum over tokens of the top-1
        # softmax(norms) score, tokens]. 1.0 means the softmax is one-hot (the
        # layer-0 collapse). Per rank, not checkpointed; log_values reads and resets it
        self.top1_sums = nn.Buffer(torch.zeros(2), persistent=False)
        # Training forwards since the last log on this rank: [sum of the balance term
        # E * sum f P, forwards], logged as balance_loss when aux_loss_coef > 0
        self.balance_sums = nn.Buffer(torch.zeros(2), persistent=False)

    def extra_repr(self) -> str:
        return (
            f"rank={self.rank}, bias_on={self.bias_on}, "
            f"aux_loss_coef={self.aux_loss_coef}, {super().extra_repr()}"
        )

    def balance_loss(self, scores: Tensor, expert_index: Tensor) -> Tensor:
        """E * sum_i f_i * P_i over these N tokens (B0's), 0-dim fp32; 1 at balance"""
        fraction = self.count_load(expert_index) / (
            scores.shape[0] * self.num_experts_per_tok
        )
        return self.num_experts * (fraction * scores.mean(dim=0)).sum()

    def router_logits(self, hidden: Tensor, input_ids: Tensor | None) -> Tensor:
        """hidden is already the [N, E] expert norms; in fp32 as B1's logits"""
        return hidden.float()

    def forward(self, hidden: Tensor, input_ids: Tensor | None) -> Routing:
        """
        bias_on="scores": B1's forward, unchanged. bias_on="logits": the selection
        and the weights on the norms (see the class docstring); Routing.scores stays
        softmax over all E norms, for the logs and the analyses
        """
        logits = self.router_logits(hidden, input_ids)
        scores = self.score(logits)
        if self.bias_on == "logits":
            biased = logits.detach() + self.expert_bias
            expert_index = biased.topk(self.num_experts_per_tok, dim=-1).indices
            weight = logits.gather(1, expert_index).softmax(dim=-1)
        else:
            expert_index = self.select(scores)
            weight = self.combine_weights(scores, expert_index)
        aux_loss = None
        if self.training:
            self.step_load += self.count_load(expert_index)
            with torch.no_grad():
                top1 = scores.detach().max(dim=-1).values
                self.top1_sums += torch.stack([top1.sum(), torch.ones_like(top1).sum()])
            if self.aux_loss_coef > 0:
                balance = self.balance_loss(scores, expert_index)
                self.balance_sums += torch.stack(
                    [balance.detach(), torch.ones_like(balance)]
                )
                aux_loss = self.aux_loss_coef * balance
        return Routing(
            expert_index, weight, aux_loss=aux_loss, logits=logits, scores=scores
        )

    def log_values(self) -> dict[str, Tensor]:
        """
        B1's bias spread, plus top1_score: the mean top-1 softmax(norms) score over
        this rank's training tokens since the last log (rank 0's, not all-reduced;
        RoutingStats logs it as moe/Lxx/top1_score). Resets the sums
        """
        values = super().log_values()
        sums = self.top1_sums
        values["top1_score"] = sums[0] / sums[1].clamp(min=1)
        sums.zero_()
        if self.aux_loss_coef > 0:
            balance = self.balance_sums
            values["balance_loss"] = balance[0] / balance[1].clamp(min=1)
            balance.zero_()
        return values


class LowRankSwiGLU(nn.Module):
    """
    One AoE expert, down(silu(gate_proj(gate_down(x))) * up(x)). gate_down is [r, d],
    gate_proj [f, r]. The block runs gate_down for all experts at once and gate_proj on
    its result, so forward here is only the plain-module reference (tests)
    """

    def __init__(self, hidden_size: int, intermediate_size: int, rank: int) -> None:
        super().__init__()
        self.gate_down = nn.Linear(hidden_size, rank, bias=False)
        self.gate_proj = nn.Linear(rank, intermediate_size, bias=False)
        # The muP init gives every hidden matrix std sigma * sqrt(base_fan_in / fan_in),
        # which is sigma for gate_proj (its rank has no width to transfer from). Then
        # x A B would be sqrt(r) * sigma times smaller than a dense gate's x W (0.16-0.32
        # at sigma 0.02). With std 1 / sqrt(r) instead, each entry of x A B has the
        # same std as a dense gate_proj's output at init, sigma * ||x||.
        # LlamaCausalLM._init_weights reads this attribute
        self.gate_proj.init_std = rank**-0.5  # ty: ignore[unresolved-attribute]
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.gate_proj(self.gate_down(x))
        return self.down_proj(F.silu(gate) * self.up_proj(x))


class AutonomyOfExpertsBlock(MoEFeedForward):
    """
    MoEFeedForward with AoE's experts and self-selection. The shared expert, the
    routing hook (capture_routing / override_routing), the routing statistics (here
    the logit_* metrics are the expert norms) and the dispatch are MoEFeedForward's
    """

    def __init__(self, config: MoEConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        router = cast(AutonomyOfExpertsRouter, self.router)
        self.rank = router.rank
        self.experts = nn.ModuleList(
            LowRankSwiGLU(config.hidden_size, config.moe_intermediate_size, self.rank)
            for _ in range(config.num_experts)
        )

    def expert_projections(self, flat: Tensor) -> tuple[Tensor, Tensor]:
        """
        [N, d] -> every expert's low-rank projection [N, E, r] (bf16 under autocast)
        and its L2 norm [N, E] in fp32. One [N, d] x [d, E * r] matmul; the norm
        upcasts inside the reduction, so no fp32 copy of the projections is kept
        """
        experts = [cast(LowRankSwiGLU, expert) for expert in self.experts]
        stacked = torch.cat([e.gate_down.weight for e in experts])  # [E * r, d]
        projected = F.linear(flat, stacked).view(-1, self.num_experts, self.rank)
        norms = torch.linalg.vector_norm(projected, dim=-1, dtype=torch.float32)
        return projected, norms

    def forward(self, hidden: Tensor, input_ids: Tensor | None = None) -> Tensor:
        """[B, T, d] hidden states and their [B, T] token ids -> [B, T, d]"""
        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-1])
        num_tokens = flat.shape[0]
        flat_ids = input_ids.reshape(-1) if input_ids is not None else None

        projected, norms = self.expert_projections(flat)
        routing: Routing = self.router(norms, flat_ids)
        if self.routing_hook is not None:
            routing = self.routing_hook(self, routing)
        output, load = self.low_rank_experts(
            flat, projected, routing.expert_index, routing.weight
        )
        if self.training:
            self.routing_counts[: self.num_experts] += load
            self.routing_counts[self.num_experts] += num_tokens
            if routing.logits is not None:
                self._accumulate_logit_stats(routing.logits)
        if self.shared_experts is not None:
            output = output + self.shared_experts(flat)
        if routing.aux_loss is not None and torch.is_grad_enabled():
            output = attach_aux_loss(output, routing.aux_loss, num_tokens)
        return output.reshape(shape)

    def low_rank_experts(
        self, flat: Tensor, projected: Tensor, expert_index: Tensor, weight: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        MoEFeedForward.routed_experts, except that each slot's gate input is its
        expert's projection of its token, projected[t, e] [r], instead of x_t [d]:
        gate = projected[t, e] B_e, reused from the scoring, not recomputed
        """
        num_tokens, slots = expert_index.shape
        num_experts = self.num_experts

        flat_index = expert_index.reshape(-1)
        valid = flat_index >= 0
        group = torch.where(valid, flat_index, num_experts)
        order = torch.argsort(group, stable=True)
        counts = torch.zeros(num_experts + 1, dtype=torch.int64, device=flat.device)
        counts.scatter_add_(0, group, torch.ones_like(group))
        offsets = counts[:num_experts].cumsum(0).to(torch.int32)

        sorted_valid = valid[order].unsqueeze(-1)
        token = order // slots
        rows = torch.where(sorted_valid, flat[token], 0.0)
        # Row (t, e) of projected viewed as [N * E, r]; an empty slot reads expert 0's
        # (any valid row) and is masked. A token's k experts are distinct, so no two
        # rows gather the same projection and the backward's scatter never collides
        sorted_expert = group[order].clamp(max=num_experts - 1)
        low = projected.reshape(-1, self.rank)[token * num_experts + sorted_expert]
        low = torch.where(sorted_valid, low, 0.0)

        experts = [cast(LowRankSwiGLU, expert) for expert in self.experts]
        gate = grouped_linear(low, [e.gate_proj.weight for e in experts], offsets)
        up = grouped_linear(rows, [e.up_proj.weight for e in experts], offsets)
        down = grouped_linear(
            F.silu(gate) * up, [e.down_proj.weight for e in experts], offsets
        )
        down = torch.where(sorted_valid, down, 0.0)

        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        per_slot = down[inverse].reshape(num_tokens, slots, -1)
        slot_weight = torch.where(valid, weight.reshape(-1), 0.0).reshape(
            num_tokens, slots, 1
        )
        combined = (per_slot.float() * slot_weight.float()).sum(dim=1)
        return combined.to(down.dtype), counts[:num_experts]


# build_moe_block builds this block for the router
AutonomyOfExpertsRouter.block_class = AutonomyOfExpertsBlock  # ty: ignore[unresolved-attribute]


def low_rank_dim(config: Any) -> int | None:  # noqa: ANN401
    """The AoE rank r of a config, or None for any other router"""
    if getattr(config, "router", None) != "autonomy_of_experts":
        return None
    return int(config.router_options["rank"])
