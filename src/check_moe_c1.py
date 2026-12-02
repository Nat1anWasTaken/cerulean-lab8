"""
Checks of C1's ExpertChoiceRouter (src/moe.py) that a training run's metrics can't
show. Run them on a compute node (one GPU), e.g. on GB200:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:30:00 --output=logs/%x-%j.out \
        --job-name=check-moe-c1 --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen python -m src.check_moe_c1'

1. Training selection: in every group (sequence) every expert takes exactly C = T k / E
   tokens, the top-C by score; the slots hold a token's selected experts (its S best
   when more picked it), and the weights are their sigmoid scores.
2. The predictor's BCE trains the predictor only: no gradient reaches the hidden
   states or the gate from it, while the LM side reaches the gate through the weights.
3. Causality: in eval mode (predictor routing) changing later tokens never changes an
   earlier position's logits; with eval_routing="expert_choice" it does.
4. Eval-time expert choice with a token mask: padding is never selected, and each row's
   experts take ceil(valid * k / E) of its real tokens.
5. A full model trains (loss falls) and the router's log_values are sane.

Each check prints PASS or raises.
"""

import math
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812
from transformers.modeling_outputs import CausalLMOutputWithPast

from .model import LlamaCausalLM, ScalingLlamaConfig
from .moe import (
    ExpertChoiceRouter,
    moe_blocks,
    routing_token_mask,
    set_eval_routing,
)
from .trainer import autocast

GROUP = 64


def small_config() -> ScalingLlamaConfig:
    return ScalingLlamaConfig(
        vocab_size=1024,
        hidden_size=128,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        tie_word_embeddings=True,
        num_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=1,
        moe_intermediate_size=64,
        router="expert_choice",
        router_options={"predictor_weight": 0.1, "slots": 4, "group_size": GROUP},
    )


def logits_of(model: LlamaCausalLM, input_ids: torch.Tensor) -> torch.Tensor:
    with autocast(input_ids.device):
        output = model.forward(
            input_ids=cast(torch.LongTensor, input_ids), return_logits=True
        )
    logits = cast(CausalLMOutputWithPast, output).logits
    assert logits is not None
    return logits.float()


def routers(model: LlamaCausalLM) -> list[ExpertChoiceRouter]:
    return [cast(ExpertChoiceRouter, block.router) for block in moe_blocks(model)]


def check_selection(router: ExpertChoiceRouter, device: torch.device) -> None:
    router.train()
    groups, experts, k = 3, router.num_experts, router.num_experts_per_tok
    hidden = torch.randn(groups * GROUP, router.hidden_size, device=device)
    routing = router(hidden, None)
    scores = torch.sigmoid(router.gate(hidden).float())
    selected = router.expert_choice(scores)
    per_group = selected.reshape(groups, GROUP, experts).sum(dim=1)
    capacity = GROUP * k // experts
    assert (per_group == capacity).all(), per_group
    # The top-C by score: every selected score >= every unselected one, per group/expert
    grouped = scores.reshape(groups, GROUP, experts)
    chosen = selected.reshape(groups, GROUP, experts)
    low = grouped.masked_fill(~chosen, 2.0).amin(dim=1)
    high = grouped.masked_fill(chosen, -1.0).amax(dim=1)
    assert (low >= high).all()
    assert abs(selected.sum(dim=-1).float().mean().item() - k) < 1e-6
    # Slots: a token's selected experts, the S best when more picked it
    index, weight = routing.expert_index, routing.weight
    valid = index >= 0
    count = selected.sum(dim=-1)
    assert torch.equal(valid.sum(dim=-1), count.clamp(max=router.slots))
    for token in range(index.shape[0]):
        experts_in = set(index[token][valid[token]].tolist())
        picked = set(selected[token].nonzero().flatten().tolist())
        assert experts_in <= picked
        if count[token] <= router.slots:
            assert experts_in == picked
        else:
            kept_min = scores[token, list(experts_in)].min()
            dropped = picked - experts_in
            assert (scores[token, list(dropped)] <= kept_min).all()
    expected = torch.where(valid, scores.gather(1, index.clamp(min=0)), 0.0)
    torch.testing.assert_close(weight, expected)
    print(
        f"PASS selection: {capacity} tokens per expert and group, "
        f"{count.float().mean().item():.2f} experts per token, "
        f"{(count > router.slots).float().mean().item():.3f} of tokens truncated"
    )


def check_gradients(router: ExpertChoiceRouter, device: torch.device) -> None:
    router.train()
    router.zero_grad(set_to_none=True)
    hidden = torch.randn(GROUP, router.hidden_size, device=device, requires_grad=True)
    routing = router(hidden, None)
    assert routing.aux_loss is not None
    routing.aux_loss.backward(retain_graph=True)
    assert hidden.grad is None or hidden.grad.abs().max() == 0
    assert router.gate.weight.grad is None or router.gate.weight.grad.abs().max() == 0
    predictor_grads = [p.grad for p in router.predictor.parameters()]
    assert all(g is not None and g.abs().max() > 0 for g in predictor_grads)
    # The LM side: the weights reach the gate
    router.zero_grad(set_to_none=True)
    routing.weight.sum().backward()
    assert (
        router.gate.weight.grad is not None and router.gate.weight.grad.abs().max() > 0
    )
    assert all(p.grad is None for p in router.predictor.parameters())
    print("PASS gradients: BCE trains the predictor only, the weights train the gate")


def check_causality(model: LlamaCausalLM, device: torch.device) -> None:
    model.eval()
    input_ids = torch.randint(0, 1024, (2, GROUP), device=device)
    changed = input_ids.clone()
    cut = GROUP // 2
    changed[:, cut:] = torch.randint(0, 1024, (2, GROUP - cut), device=device)
    mask = torch.ones_like(input_ids, dtype=torch.bool)
    with torch.no_grad(), routing_token_mask(model, mask):
        set_eval_routing(model, "predictor")
        a, b = logits_of(model, input_ids), logits_of(model, changed)
        causal_diff = (a[:, :cut] - b[:, :cut]).abs().max().item()
        set_eval_routing(model, "expert_choice")
        c, d = logits_of(model, input_ids), logits_of(model, changed)
        ec_diff = (c[:, :cut] - d[:, :cut]).abs().max().item()
    set_eval_routing(model, "predictor")
    assert causal_diff < 1e-3, causal_diff
    assert ec_diff > max(causal_diff, 1e-3), ec_diff
    print(
        f"PASS causality: predictor routing max |diff| before the change "
        f"{causal_diff}, expert-choice routing {ec_diff:.3e}"
    )


def check_masked_eval(router: ExpertChoiceRouter, device: torch.device) -> None:
    router.eval()
    rows, width = 3, 40
    lengths = [40, 25, 7]
    mask = torch.zeros(rows, width, dtype=torch.bool, device=device)
    for row, length in enumerate(lengths):
        mask[row, width - length :] = True  # left padding, as flock pads
    hidden = torch.randn(rows * width, router.hidden_size, device=device)
    router.token_mask = mask
    try:
        scores = torch.sigmoid(router.gate(hidden).float())
        selected = router.expert_choice(scores).reshape(rows, width, -1)
    finally:
        router.token_mask = None
    assert not selected[~mask].any()
    k, experts = router.num_experts_per_tok, router.num_experts
    for row, length in enumerate(lengths):
        expected = math.ceil(length * k / experts)
        assert (selected[row].sum(dim=0) == expected).all(), (row, selected[row].sum(0))
    print("PASS masked eval: padding never selected, ceil(valid k / E) per expert")


def check_training(model: LlamaCausalLM, device: torch.device) -> None:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    input_ids = torch.randint(0, 1024, (4, GROUP), device=device)
    # A learnable sequence: every row repeats one random block
    input_ids[:, GROUP // 2 :] = input_ids[:, : GROUP // 2]
    losses = []
    for _ in range(60):
        logits = logits_of(model, input_ids)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        model.after_optimizer_step()
        losses.append(loss.item())
    values = {
        key: value.item() for key, value in routers(model)[0].log_values().items()
    }
    assert losses[-1] < losses[0] - 1.0, losses
    hist = sum(v for key, v in values.items() if key.startswith("ec_count_"))
    assert abs(hist - 1.0) < 1e-5, hist
    assert values["pred_bce"] < 0.69, values
    print(
        f"PASS training: loss {losses[0]:.3f} -> {losses[-1]:.3f}; layer 0 "
        + ", ".join(f"{key} {value:.3f}" for key, value in sorted(values.items()))
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = LlamaCausalLM(small_config()).to(device)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
    router = routers(model)[0]
    check_selection(router, device)
    check_gradients(router, device)
    check_masked_eval(router, device)
    check_causality(model, device)
    check_training(model, device)
    print("all checks passed")


if __name__ == "__main__":
    main()
