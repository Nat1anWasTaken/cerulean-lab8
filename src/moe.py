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

import contextlib
import math
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, replace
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
    logits: optional [N, E] fp32, the router's raw per-expert outputs before any score
        function (gate(x) for a linear router). MoEFeedForward logs their statistics
        (RoutingStats, moe/LNN/logit_*) when a router returns them.
    scores: optional [N, E] fp32, the per-expert affinities the weights are taken from
        (sigmoid(logits) for B1), without any balancing bias. Not used by the block;
        kept for analysis hooks (capture_routing), e.g. to rebuild the weights of an
        alternative route.
    """

    expert_index: Tensor
    weight: Tensor
    aux_loss: Tensor | None = None
    logits: Tensor | None = None
    scores: Tensor | None = None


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

    def log_values(self) -> dict[str, Tensor]:
        """
        Scalars about the router's own state to log as moe/LNN/<key> on log steps (e.g.
        its balancing bias), each a 0-dim tensor. They are logged as rank 0 holds them,
        so they must be identical on every rank (state updated from all-reduced
        statistics is). Nothing by default
        """
        return {}


RouterFactory = Callable[..., Router]
ROUTERS: dict[str, RouterFactory] = {}


def register_router[F: RouterFactory](name: str) -> Callable[[F], F]:
    """Register a router class (or factory) under name; returns it unchanged"""

    def register(factory: F) -> F:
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
        return Routing(expert_index, top_scores.softmax(dim=-1), logits=scores)


def sqrt_softplus(logits: Tensor) -> Tensor:
    """DeepSeek-V4's affinity: unbounded like the logit, but growing only as sqrt(z)"""
    return F.softplus(logits).sqrt()


# Affinity functions of LossFreeBiasRouter, by its `score` option: [N, E] fp32 logits ->
# [N, E] scores. Each expert's weight is taken from its score, so a score function must
# be positive for the renormalization over the selected experts to make sense
SCORE_FUNCTIONS: dict[str, Callable[[Tensor], Tensor]] = {
    "sigmoid": torch.sigmoid,
    "sqrt_softplus": sqrt_softplus,
    "softmax": lambda logits: logits.softmax(dim=-1),
}


@register_router("lossfree_bias")
class LossFreeBiasRouter(Router):
    """
    B1, the main Stage 1 baseline: DeepSeek-V3's routing (Wang et al. 2024, Loss-Free
    Balancing; DeepSeek-V3 section 2.1.2). For N tokens and E experts, top-k:

        logits  = gate(x)                      [N, E] fp32
        scores  = score_fn(logits)             [N, E], sigmoid for B1
        index   = topk(scores + bias, k)       [N, k], the bias only picks experts
        weight  = scores[index] / sum(scores[index])   [N, k], unbiased, sums to 1

    bias [E] is a buffer, never trained by gradient. After every optimizer step it moves
    each expert's bias by a fixed amount towards balance:

        bias += bias_rate * sign(mean(load) - load)

    load[e] being how many of the step's training tokens (all micro batches, all ranks)
    picked expert e. An overloaded expert's bias drops, so fewer tokens pick it next step;
    nothing about balance enters the loss or the router's gradient.

    The experiments that change one link of this pipeline subclass it and override one
    method, leaving the rest as B1 has it:

        router_logits(hidden, input_ids)  the [N, E] logits (a linear gate here)
        score(logits)                     the affinity (or pass score="sqrt_softplus")
        select(scores)                    which experts each token goes to
        combine_weights(scores, index)    the weights of the selected experts
        count_load(index)                 the load the bias balances (e.g. real experts
                                          only, for null experts)
        update_bias(load)                 the bias update rule

    Options (--router-options):
        score: a key of SCORE_FUNCTIONS, "sigmoid" by default
        bias_rate: the bias update speed (B1's tuned hyperparameter), 1e-3 by default
    """

    def __init__(
        self,
        config: MoEConfig,
        layer_idx: int,
        score: str = "sigmoid",
        bias_rate: float = 1e-3,
    ) -> None:
        super().__init__(config, layer_idx)
        if score not in SCORE_FUNCTIONS:
            raise ValueError(
                f"unknown score {score!r}, expected one of {sorted(SCORE_FUNCTIONS)}"
            )
        if bias_rate < 0:
            raise ValueError(f"bias_rate must be >= 0, got {bias_rate}")
        self.score_name = score
        self.score_fn = SCORE_FUNCTIONS[score]
        self.bias_rate = bias_rate
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        # fp32 and persistent: the bias is training state, checkpointed with the model
        # (resume.pt and moe_model.safetensors), so a resumed run and an eval of a
        # checkpoint route exactly as training did at that step
        self.expert_bias = nn.Buffer(torch.zeros(config.num_experts))
        # Routed slots per expert over this step's training micro batches, on this rank.
        # Not persistent: it is zeroed after every step, and a checkpoint is only ever
        # taken between steps
        self.step_load = nn.Buffer(torch.zeros(config.num_experts), persistent=False)

    def extra_repr(self) -> str:
        return f"score={self.score_name}, bias_rate={self.bias_rate}"

    def router_logits(self, hidden: Tensor, input_ids: Tensor | None) -> Tensor:
        """[N, d] -> [N, E] in fp32: under autocast the matmul gives bf16, and both the
        score function and the ordering of nearly tied experts are worth the precision"""
        return self.gate(hidden).float()

    def score(self, logits: Tensor) -> Tensor:
        return self.score_fn(logits)

    def select(self, scores: Tensor) -> Tensor:
        """[N, E] scores -> [N, k] expert indices: top-k of the biased scores"""
        biased = scores.detach() + self.expert_bias
        return biased.topk(self.num_experts_per_tok, dim=-1).indices

    def combine_weights(self, scores: Tensor, expert_index: Tensor) -> Tensor:
        """The selected experts' unbiased scores, renormalized to sum to 1 per token.
        Gradients reach the gate through these scores only. The 1e-20 is DeepSeek-V3's
        guard; every score function here is positive, so it never matters in practice"""
        selected = scores.gather(1, expert_index)
        return selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)

    def count_load(self, expert_index: Tensor) -> Tensor:
        """[N, k] -> [E] routed slots per expert. scatter_add into a fixed size, not
        bincount, whose data-dependent output size would break the compiled graph"""
        flat = expert_index.reshape(-1)
        load = torch.zeros(self.num_experts, device=flat.device, dtype=torch.float32)
        return load.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))

    def forward(self, hidden: Tensor, input_ids: Tensor | None) -> Routing:
        logits = self.router_logits(hidden, input_ids)
        scores = self.score(logits)
        expert_index = self.select(scores)
        weight = self.combine_weights(scores, expert_index)
        # Training tokens only: evals run in eval mode and must never move the bias
        if self.training:
            self.step_load += self.count_load(expert_index)
        return Routing(expert_index, weight, logits=logits, scores=scores)

    @torch.no_grad()
    def update_bias(self, load: Tensor) -> None:
        """
        load: [E], the step's global load. sign() makes the step size independent of
        how unbalanced the load is and of the batch size; an expert exactly at the mean
        (sign 0) keeps its bias
        """
        self.expert_bias += self.bias_rate * torch.sign(load.mean() - load)

    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        load = self.step_load
        # Every rank's bias must stay identical, so all of them update from the global
        # load: one all-reduce of E floats per MoE layer and step
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(load)
        # No `if load.sum() > 0` guard, which would sync with the GPU in every layer:
        # an all-zero load (a step without training forwards) is at its mean
        # everywhere, so sign() is 0 and the bias stays
        self.update_bias(load)
        load.zero_()

    def log_values(self) -> dict[str, Tensor]:
        """The bias's spread, identical on every rank (RoutingStats logs it)"""
        bias = self.expert_bias
        return {
            "bias_min": bias.min(),
            "bias_max": bias.max(),
            "bias_std": bias.std(),
        }


EXPERT_CHOICE_EVAL_ROUTINGS = ("predictor", "expert_choice")


@register_router("expert_choice")
class ExpertChoiceRouter(LossFreeBiasRouter):
    """
    C1: Expert Choice routing (Zhou et al. 2022) with a causal predictor for inference
    (Mixture-of-Depths, Raposo et al. 2024; MoMa). B1's sigmoid gate, but the experts
    choose the tokens. For a group of T tokens and E experts, top-k target k:

        scores   = sigmoid(gate(x))                          [T, E] fp32
        selected = each expert's top-C tokens by score       [T, E] bool,
                   C = T * k / E, so the mean is k experts per token and every
                   expert gets exactly C tokens (balanced by construction, no bias)
        slots    = a token's selected experts, its S highest-scoring ones if more
                   than S picked it (truncation), the rest of the S slots empty (-1)
        weight   = scores of the slots' experts, not renormalized

    The group is one training sequence: every group_size consecutive tokens of the
    flattened micro batch, i.e. one 4096-token row (rows are flattened row by row).
    Tokens of every document packed into that row compete for the same C places.

    An expert's choice of token t depends on the scores of every other token of the
    row, later ones included, which decoding can't see. So a predictor, a small MLP
    on the detached hidden state, learns with BCE whether each (token, expert) pair is
    selected:

        aux_loss = predictor_weight * mean over [T, E] of BCE(predictor(x), selected)

    The input is detached, so this loss trains the predictor only, never the trunk or
    the gate. In eval mode (evals, generation) the predictor decides, causally: expert
    e is selected for token t when its predicted probability is above 1/2, then the
    same slot cap and weights. eval_routing = "expert_choice" (set_eval_routing) makes
    eval mode use the training-time expert choice instead, to measure the causal gap;
    it groups by the rows of the token_mask that TrainingScorer sets (routing_token_mask),
    padding excluded, with C = valid tokens * k / E per row (a fraction rounds up).

    The weights are the raw sigmoid scores, as Expert Choice uses its gating values:
    renormalizing over the selected experts would give a token picked by one expert
    weight 1 and its gate no gradient, and hide how many experts picked it.

    Options (--router-options):
        predictor_weight: the BCE loss coefficient (C1's tuned hyperparameter)
        slots: S, the most experts one token can use (default 2k)
        group_size: tokens per selection group in training (default 4096, --seq-len)
    """

    def __init__(
        self,
        config: MoEConfig,
        layer_idx: int,
        predictor_weight: float = 0.1,
        slots: int | None = None,
        group_size: int = 4096,
    ) -> None:
        # B1's gate and sigmoid; its balancing bias stays 0 (bias_rate 0, never updated)
        super().__init__(config, layer_idx, score="sigmoid", bias_rate=0.0)
        k, num_experts = self.num_experts_per_tok, self.num_experts
        if group_size * k % num_experts != 0:
            raise ValueError(
                f"group_size * k ({group_size} * {k}) must be a multiple of "
                f"num_experts ({num_experts})"
            )
        self.predictor_weight = predictor_weight
        self.slots = slots if slots is not None else 2 * k
        self.group_size = group_size
        self.capacity = group_size * k // num_experts
        # Its hidden width is the experts' (512 at S), a fan_in the muP init knows
        self.predictor = nn.Sequential(
            nn.Linear(config.hidden_size, config.moe_intermediate_size, bias=False),
            nn.SiLU(),
            nn.Linear(config.moe_intermediate_size, num_experts),
        )
        # Not state: set around one eval forward (routing_token_mask, set_eval_routing)
        self.token_mask: Tensor | None = None
        self.eval_routing = "predictor"
        # Training statistics since the last log, per rank (stat_names); summed
        # over ranks in log_values, which RoutingStats.collect calls on every rank
        bins = self.slots + 2
        self.stat_names = (
            ["tokens", "selected", "kept", "truncated_tokens", "predicted"]
            + ["true_positive", "bce_sum"]
            + [f"ec_count_{i}" for i in range(bins - 1)]
            + [f"ec_count_gt{self.slots}"]
            + [f"pred_count_{i}" for i in range(bins - 1)]
            + [f"pred_count_gt{self.slots}"]
        )
        self.stats = nn.Buffer(torch.zeros(len(self.stat_names)), persistent=False)

    def extra_repr(self) -> str:
        return (
            f"predictor_weight={self.predictor_weight}, slots={self.slots}, "
            f"group_size={self.group_size}, capacity={self.capacity}"
        )

    def expert_choice(self, scores: Tensor) -> Tensor:
        """[N, E] scores -> [N, E] bool, each expert's top tokens within each group"""
        scores = scores.detach()
        num_tokens, num_experts = scores.shape
        if self.token_mask is None:
            # Training: N = rows * group_size, every expert takes exactly C per row
            groups = scores.reshape(-1, self.group_size, num_experts)
            top = groups.topk(self.capacity, dim=1).indices
            selected = torch.zeros_like(groups, dtype=torch.bool)
            selected.scatter_(1, top, True)
            return selected.reshape(num_tokens, num_experts)
        # Eval with eval_routing="expert_choice": rows of different lengths and padding
        mask = self.token_mask
        rows, width = mask.shape
        groups = scores.reshape(rows, width, num_experts)
        groups = groups.masked_fill(~mask.unsqueeze(-1), -torch.inf)
        order = groups.argsort(dim=1, descending=True)
        positions = torch.arange(width, device=scores.device).view(1, width, 1)
        rank = torch.empty_like(order).scatter_(1, order, positions.expand_as(order))
        capacity = mask.sum(dim=1).float() * self.num_experts_per_tok / num_experts
        selected = (rank < capacity.view(rows, 1, 1)) & mask.unsqueeze(-1)
        return selected.reshape(num_tokens, num_experts)

    def to_slots(self, scores: Tensor, selected: Tensor) -> tuple[Tensor, Tensor]:
        """[N, E] selection -> [N, S] expert_index (-1 empty) and weight. A token
        picked by more than S experts keeps its S highest-scoring ones"""
        # Sigmoid scores are in (0, 1), so -1 marks the experts not selected
        masked = torch.where(selected, scores.detach(), -1.0)
        top, expert_index = masked.topk(self.slots, dim=-1)
        valid = top >= 0
        expert_index = torch.where(valid, expert_index, -1)
        weight = scores.gather(1, expert_index.clamp(min=0))
        return expert_index, torch.where(valid, weight, 0.0)

    def forward(self, hidden: Tensor, input_ids: Tensor | None) -> Routing:
        logits = self.router_logits(hidden, input_ids)
        scores = self.score(logits)
        # The predictor runs on every forward: it is the routing at inference, and
        # in training its outputs feed the BCE and the agreement statistics
        predicted_logits = self.predictor(hidden.detach()).float()
        predicted = predicted_logits > 0

        if self.training or self.eval_routing == "expert_choice":
            selected = self.expert_choice(scores)
        else:
            selected = predicted
        expert_index, weight = self.to_slots(scores, selected)

        aux_loss = None
        if self.training:
            bce = F.binary_cross_entropy_with_logits(predicted_logits, selected.float())
            aux_loss = self.predictor_weight * bce
            self._accumulate(selected, predicted, expert_index, bce)
        return Routing(
            expert_index, weight, aux_loss=aux_loss, logits=logits, scores=scores
        )

    @torch.no_grad()
    def _accumulate(
        self, selected: Tensor, predicted: Tensor, expert_index: Tensor, bce: Tensor
    ) -> None:
        """This forward's statistics into self.stats; fixed-size tensor ops only, so
        the compiled graph has no data-dependent shapes or GPU syncs"""
        num_tokens = selected.shape[0]
        bins = self.slots + 2
        ec_count = selected.sum(dim=-1)
        pred_count = predicted.sum(dim=-1)

        def histogram(count: Tensor) -> Tensor:
            # counts above S share the last bin
            binned = count.clamp(max=bins - 1)
            out = torch.zeros(bins, device=count.device, dtype=torch.float32)
            return out.scatter_add_(0, binned, torch.ones_like(binned, dtype=out.dtype))

        scalars = torch.stack(
            [
                torch.tensor(float(num_tokens), device=selected.device),
                ec_count.sum().float(),
                (expert_index >= 0).sum().float(),
                (ec_count > self.slots).sum().float(),
                pred_count.sum().float(),
                (selected & predicted).sum().float(),
                bce.detach().float() * num_tokens,
            ]
        )
        self.stats += torch.cat([scalars, histogram(ec_count), histogram(pred_count)])

    def after_optimizer_step(self) -> None:
        """Nothing to update: expert choice is balanced without a bias"""

    def log_values(self) -> dict[str, Tensor]:
        """
        Since the last log, over all ranks (a collective: RoutingStats.collect calls it
        on every rank), on training tokens:

        ec_truncation       selected (token, expert) pairs dropped by the S-slot cap
        ec_truncated_tokens tokens picked by more than S experts
        ec_count_i          fraction of tokens picked by i experts (gt{S}: more than S)
        pred_experts_per_token   the predictor's mean experts per token (target k)
        pred_count_i        the same histogram for the predictor's (causal) choice
        pred_precision, pred_recall   of the predictor against the expert choice
        pred_bce            the predictor's BCE (unweighted), mean per pair
        """
        stats = self.stats.clone()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(stats)
        self.stats.zero_()
        named = dict(zip(self.stat_names, stats, strict=True))
        tokens = named["tokens"].clamp(min=1)
        values = {
            "ec_truncation": 1 - named["kept"] / named["selected"].clamp(min=1),
            "ec_truncated_tokens": named["truncated_tokens"] / tokens,
            "pred_experts_per_token": named["predicted"] / tokens,
            "pred_precision": named["true_positive"] / named["predicted"].clamp(min=1),
            "pred_recall": named["true_positive"] / named["selected"].clamp(min=1),
            "pred_bce": named["bce_sum"] / tokens,
        }
        for name, value in named.items():
            if name.startswith(("ec_count_", "pred_count_")):
                values[name] = value / tokens
        return values


@contextlib.contextmanager
def routing_token_mask(model: nn.Module, mask: Tensor) -> Generator[None]:
    """
    For the forwards inside the block, tell every router that groups tokens by
    sequence (ExpertChoiceRouter) the batch's layout: mask [rows, width] bool, True at
    real tokens, the flattened tokens being rows * width in row order. Other routers
    ignore it. TrainingScorer sets it around every eval forward
    """
    routers = [
        block.router
        for block in moe_blocks(model)
        if isinstance(block.router, ExpertChoiceRouter)
    ]
    for router in routers:
        router.token_mask = mask
    try:
        yield
    finally:
        for router in routers:
            router.token_mask = None


def set_eval_routing(model: nn.Module, routing: str) -> None:
    """How every ExpertChoiceRouter of model routes in eval mode: "predictor" (causal,
    the default) or "expert_choice" (the training-time selection, for the causal gap)"""
    if routing not in EXPERT_CHOICE_EVAL_ROUTINGS:
        raise ValueError(
            f"unknown eval routing {routing!r}, expected {EXPERT_CHOICE_EVAL_ROUTINGS}"
        )
    routers = [
        block.router
        for block in moe_blocks(model)
        if isinstance(block.router, ExpertChoiceRouter)
    ]
    if not routers:
        raise ValueError("the model has no expert_choice router")
    for router in routers:
        router.eval_routing = routing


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


RoutingHook = Callable[["MoEFeedForward", Routing], Routing]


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
        # Training-time router logit statistics since the last log, for RoutingStats,
        # when the router returns its logits: [sum of logits, sum of squared logits,
        # sum over tokens of the token's logit L2 norm], and the max logit seen. Per
        # rank, like routing_counts
        self.logit_sums = nn.Buffer(torch.zeros(3), persistent=False)
        self.logit_max = nn.Buffer(torch.full((1,), -torch.inf), persistent=False)
        # Analysis hook (capture_routing, override_routing): called with this block and
        # its router's Routing, it returns the Routing the block runs. None in training,
        # where it costs one attribute check that dynamo turns into a guard
        self.routing_hook: RoutingHook | None = None

    def forward(self, hidden: Tensor, input_ids: Tensor | None = None) -> Tensor:
        """[B, T, d] hidden states and their [B, T] token ids -> [B, T, d]"""
        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-1])
        num_tokens = flat.shape[0]
        flat_ids = input_ids.reshape(-1) if input_ids is not None else None

        routing = self.router(flat, flat_ids)
        if self.routing_hook is not None:
            routing = self.routing_hook(self, routing)
        output, load = self.routed_experts(flat, routing.expert_index, routing.weight)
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

    @torch.no_grad()
    def _accumulate_logit_stats(self, logits: Tensor) -> None:
        """[N, E] router logits into logit_sums / logit_max; a few reductions of an
        [N, E] tensor, small next to the experts' matmuls"""
        logits = logits.detach().float()
        self.logit_sums += torch.stack(
            [
                logits.sum(),
                logits.square().sum(),
                torch.linalg.vector_norm(logits, dim=-1).sum(),
            ]
        )
        self.logit_max.copy_(torch.maximum(self.logit_max, logits.max().reshape(1)))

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
    Per-layer routing metrics of a model's MoE blocks, logged by the trainer on log
    steps, as ParameterStats logs the weights. Every rank calls collect() (all-reduces),
    rank 0 turns its values into metrics with to_metrics. Over the steps since the last
    log, on training tokens only:

    moe/L03/max_vio            (max load - mean load) / mean load, the load being each
                               expert's routed slots (Wang et al. 2024, Loss-Free
                               Balancing's MaxVio over the interval): 0 is perfect
                               balance, 1 means the busiest expert got twice the mean
    moe/L03/experts_per_token  routed slots filled per token, k for a top-k router
    moe/max_vio, moe/experts_per_token   the means over layers

    and, for routers that return Routing.logits ([N, E] before the score function):

    moe/L03/logit_mean         mean router logit over tokens and experts
    moe/L03/logit_std          their standard deviation (over tokens and experts)
    moe/L03/logit_norm         mean over tokens of the token's [E] logit L2 norm
    moe/L03/logit_max          the largest logit seen since the last log
    moe/logit_norm, moe/logit_max        the mean over layers, the max over layers

    and every router's own log_values() (e.g. B1's moe/L03/bias_min, _max, _std), as
    rank 0 holds them after the step's update.
    """

    # Values per block in collect()'s summed part: E counts + tokens, then logit_sums
    LOGIT_SUMS = 3

    def __init__(self, blocks: list[MoEFeedForward]) -> None:
        self.blocks = blocks
        self._router_keys: list[list[str]] | None = None

    @classmethod
    def for_model(cls, model: nn.Module) -> RoutingStats | None:
        """None for a model without MoE blocks"""
        blocks = [m for m in model.modules() if isinstance(m, MoEFeedForward)]
        return cls(blocks) if blocks else None

    @torch.no_grad()
    def collect(self) -> Tensor:
        """
        Every block's counts and logit sums summed over all ranks, its logit max maxed
        over them, then its routers' log values, flattened in that order, and every
        block's statistics reset. A collective: every rank must call it
        """
        sums = torch.cat(
            [
                torch.cat([block.routing_counts, block.logit_sums])
                for block in self.blocks
            ]
        )
        maxes = torch.cat([block.logit_max for block in self.blocks])
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums)
            torch.distributed.all_reduce(maxes, op=torch.distributed.ReduceOp.MAX)
        for block in self.blocks:
            block.routing_counts.zero_()
            block.logit_sums.zero_()
            block.logit_max.fill_(-torch.inf)

        router_values = [block.router.log_values() for block in self.blocks]
        self._router_keys = [sorted(values) for values in router_values]
        extra = [
            values[key].detach().float().reshape(1)
            for values, keys in zip(router_values, self._router_keys, strict=True)
            for key in keys
        ]
        return torch.cat([sums, maxes.float(), *extra])

    def num_values(self) -> int:
        """The length of collect()'s result; call it after collect()"""
        assert self._router_keys is not None, "collect() first"
        per_block = sum(
            block.routing_counts.numel() + self.LOGIT_SUMS + 1 for block in self.blocks
        )
        return per_block + sum(len(keys) for keys in self._router_keys)

    def to_metrics(self, values: list[float]) -> dict[str, float]:
        """values is collect()'s result, read back to the CPU"""
        assert self._router_keys is not None, "collect() first"
        metrics: dict[str, float] = {}
        max_vios, per_token, norms, logit_maxes = [], [], [], []

        sums_size = sum(
            block.routing_counts.numel() + self.LOGIT_SUMS for block in self.blocks
        )
        sums, rest = values[:sums_size], values[sums_size:]
        maxes, extra = rest[: len(self.blocks)], rest[len(self.blocks) :]

        offset = 0
        for index, block in enumerate(self.blocks):
            size = block.routing_counts.numel()
            load, tokens = sums[offset : offset + size - 1], sums[offset + size - 1]
            logit_sum, logit_square_sum, norm_sum = sums[
                offset + size : offset + size + self.LOGIT_SUMS
            ]
            offset += size + self.LOGIT_SUMS
            layer = f"moe/L{block.layer_idx:02d}"
            if tokens > 0:
                mean = sum(load) / len(load)
                max_vio = (max(load) - mean) / mean if mean > 0 else 0.0
                metrics[f"{layer}/max_vio"] = max_vio
                metrics[f"{layer}/experts_per_token"] = sum(load) / tokens
                max_vios.append(max_vio)
                per_token.append(sum(load) / tokens)
            # A router without logits leaves its sums at 0 and its max at -inf
            if tokens > 0 and maxes[index] > -math.inf:
                count = tokens * len(load)
                logit_mean = logit_sum / count
                variance = max(logit_square_sum / count - logit_mean**2, 0.0)
                metrics[f"{layer}/logit_mean"] = logit_mean
                metrics[f"{layer}/logit_std"] = math.sqrt(variance)
                metrics[f"{layer}/logit_norm"] = norm_sum / tokens
                metrics[f"{layer}/logit_max"] = maxes[index]
                norms.append(norm_sum / tokens)
                logit_maxes.append(maxes[index])

        extra_offset = 0
        for block, keys in zip(self.blocks, self._router_keys, strict=True):
            for key in keys:
                metrics[f"moe/L{block.layer_idx:02d}/{key}"] = extra[extra_offset]
                extra_offset += 1

        if max_vios:
            metrics["moe/max_vio"] = sum(max_vios) / len(max_vios)
            metrics["moe/experts_per_token"] = sum(per_token) / len(per_token)
        if norms:
            metrics["moe/logit_norm"] = sum(norms) / len(norms)
            metrics["moe/logit_max"] = max(logit_maxes)
        return metrics


def moe_blocks(model: nn.Module) -> list[MoEFeedForward]:
    """Every MoE block of model, in layer order"""
    return [m for m in model.modules() if isinstance(m, MoEFeedForward)]


def _detached(routing: Routing) -> Routing:
    """A copy of routing that shares no memory or autograd graph with it"""

    def copy(tensor: Tensor | None) -> Tensor | None:
        return None if tensor is None else tensor.detach().clone()

    return Routing(
        routing.expert_index.detach().clone(),
        routing.weight.detach().clone(),
        aux_loss=copy(routing.aux_loss),
        logits=copy(routing.logits),
        scores=copy(routing.scores),
    )


@contextlib.contextmanager
def routing_hook(model: nn.Module, hook: RoutingHook) -> Generator[None]:
    """
    Set hook on every MoE block of model for the duration of the block, then clear it.
    hook(block, routing) gets the router's Routing and returns the one the block runs;
    block.layer_idx says which layer it is.

    Use it on the uncompiled forward (model.forward(...), as the evaluator does, or a
    model never compiled): a compiled model would have to recompile and trace the hook
    """
    blocks = moe_blocks(model)
    if any(block.routing_hook is not None for block in blocks):
        raise RuntimeError("a routing hook is already set")
    for block in blocks:
        block.routing_hook = hook
    try:
        yield
    finally:
        for block in blocks:
            block.routing_hook = None


@contextlib.contextmanager
def capture_routing(model: nn.Module) -> Generator[dict[int, list[Routing]]]:
    """
    Record every MoE block's Routing (expert_index, weight, logits, scores; detached
    copies on the same device) for each forward inside the block:

        with capture_routing(model) as routings:
            model.forward(input_ids=..., ...)
        routings[3][0].expert_index   # layer 3, first forward: [N, S]

    Rows are the block's flattened tokens, [B * T] in the input's order. Routing is
    unchanged, so the outputs are what they would be without the capture
    """
    records: dict[int, list[Routing]] = {
        block.layer_idx: [] for block in moe_blocks(model)
    }

    def hook(block: MoEFeedForward, routing: Routing) -> Routing:
        records[block.layer_idx].append(_detached(routing))
        return routing

    with routing_hook(model, hook):
        yield records


@contextlib.contextmanager
def override_routing(
    model: nn.Module,
    routing_for: Callable[[int, Routing], Routing] | Mapping[int, Routing],
) -> Generator[None]:
    """
    Run the MoE blocks with routings of your choice instead of their routers'.
    routing_for is either a mapping layer_idx -> Routing (layers missing from it keep
    their router's routing), or a function (layer_idx, router_routing) -> Routing, e.g.
    one that swaps a token's expert for X3's alternative routes. The router still runs
    (its routing is what the function gets), but only expert_index and weight of the
    returned Routing decide the output; a training router's load statistics still count
    its own choice. The returned weight carries gradients only if you give it some.

    replaying a capture reproduces the forward exactly:

        with capture_routing(model) as routings:
            loss_a = ...
        with override_routing(model, {i: r[0] for i, r in routings.items()}):
            loss_b = ...   # == loss_a
    """

    def hook(block: MoEFeedForward, routing: Routing) -> Routing:
        if isinstance(routing_for, Mapping):
            forced = routing_for.get(block.layer_idx)
            if forced is None:
                return routing
        else:
            forced = routing_for(block.layer_idx, routing)
        if forced.expert_index.shape[0] != routing.expert_index.shape[0]:
            raise ValueError(
                f"layer {block.layer_idx}: override routes "
                f"{forced.expert_index.shape[0]} tokens, the forward has "
                f"{routing.expert_index.shape[0]}"
            )
        # The block's own aux loss, logits and scores stay; only the routes change
        return replace(
            routing,
            expert_index=forced.expert_index.to(routing.expert_index.device),
            weight=forced.weight.to(routing.weight.device, routing.weight.dtype),
        )

    with routing_hook(model, hook):
        yield
