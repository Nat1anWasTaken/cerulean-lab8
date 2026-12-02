"""
Checks of D2's ReLU router (src/moe.py, ReLURouter, --router relu_l1) that a training
run's metrics can't show. Run them on a compute node (one GPU), as src/check_moe.py:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:30:00 --output=logs/%x-%j.out \
        --job-name=check-remoe --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen python -m src.check_remoe'

    python -m src.check_remoe [--checkpoint RUN_DIR/step-N]

1. Routing: the slots hold exactly the active experts (gate > 0), largest gate first,
   then -1; the weights are relu(logits), not renormalized; a token with more than S
   active experts keeps its S largest.
2. With S = E (no truncation) the MoE block equals the dense ReMoE formula
   sum_e relu(logit_e) * expert_e(x) + shared(x).
3. The aux loss is lambda * mean_t sum_e f_e * gate[t, e] / num_layers with
   f_e = E / (k N) * #active(e), and the gate gets a gradient from it.
4. Eval-mode forwards count nothing and add no aux loss.
5. lambda: one value for every layer, multiplied by alpha while more than k experts
   are active per token on average and divided by it while fewer are.
6. capture_routing / override_routing work with empty slots.
7. With --checkpoint: l1_coeff is in resume.pt and moe_model.safetensors, the same in
   both, past its initial value, and loads back into a model built from config.json.

Each check prints PASS or raises.
"""

import argparse
import json
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812

from .check_moe import check_capture_override, lm_loss
from .checkpoint import MOE_WEIGHTS_FILE, load_unique_state_dict
from .model import LlamaCausalLM, ScalingLlamaConfig
from .moe import ReLURouter, moe_blocks
from .trainer import autocast


def small_config(max_experts: int = 4) -> ScalingLlamaConfig:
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
        router="relu_l1",
        router_options={"alpha": 1.2, "lambda_init": 1e-3, "max_experts": max_experts},
    )


def build(config: ScalingLlamaConfig, device: torch.device) -> LlamaCausalLM:
    model = LlamaCausalLM(config).to(device)
    model.set_attn_implementation("sdpa")
    # Nonzero residual branches, so the experts' outputs reach the loss
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
    return model


def relu_routers(model: LlamaCausalLM) -> list[ReLURouter]:
    return [cast(ReLURouter, block.router) for block in moe_blocks(model)]


def check_routing(model: LlamaCausalLM, device: torch.device) -> None:
    router = relu_routers(model)[0]
    num_experts, cap = router.num_experts, router.max_experts
    hidden = torch.randn(256, router.hidden_size, device=device)
    model.eval()
    with torch.no_grad():
        routing = router(hidden, None)
    with torch.no_grad():
        gates = F.relu(router.gate(hidden).float())
    assert routing.scores is not None
    torch.testing.assert_close(routing.scores, gates)
    active = gates > 0
    counts = active.sum(dim=-1)
    truncated = int((counts - cap).clamp(min=0).sum())
    for t in range(hidden.shape[0]):
        expected = sorted(
            (e for e in range(num_experts) if bool(active[t, e])),
            key=lambda e: -float(gates[t, e]),
        )[:cap]
        got = routing.expert_index[t].tolist()
        assert got[: len(expected)] == expected, (t, got, expected)
        assert all(e == -1 for e in got[len(expected) :]), (t, got)
        filled = routing.expert_index[t] >= 0
        torch.testing.assert_close(
            routing.weight[t][filled], gates[t, routing.expert_index[t][filled]]
        )
    print(
        f"PASS slots = active experts by gate, then -1; weights = relu(logits); "
        f"active per token {counts.float().mean():.2f} (min {int(counts.min())}, "
        f"max {int(counts.max())}), cap {cap} truncates {truncated} pairs"
    )


def check_dense_equivalence(device: torch.device) -> None:
    """With S = E nothing is truncated, and the grouped dispatch must give exactly the
    dense ReLU mixture"""
    model = build(small_config(max_experts=8), device)
    model.eval()
    block = moe_blocks(model)[0]
    x = torch.randn(2, 64, block.router.hidden_size, device=device)
    with torch.no_grad():
        # bf16 under autocast, as in training (grouped_mm runs in bf16)
        with autocast(device):
            output = block(x).float()
        flat = x.reshape(-1, x.shape[-1])
        gates = F.relu(block.router.gate(flat).float())
        expected = torch.zeros_like(flat, dtype=torch.float32)
        for e, expert in enumerate(block.experts):
            expected += gates[:, e : e + 1] * expert(flat).float()
        assert block.shared_experts is not None
        expected += block.shared_experts(flat).float()
    torch.testing.assert_close(
        output.reshape(-1, x.shape[-1]), expected, rtol=3e-2, atol=3e-3
    )
    print("PASS with S = E the block equals sum_e relu(logit_e) expert_e(x) + shared(x)")


def check_aux_loss(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    routers = relu_routers(model)
    router = routers[0]
    model.train()
    hidden = torch.randn(512, router.hidden_size, device=input_ids.device)
    routing = router(hidden, None)
    router.active_hist.zero_()  # this direct call isn't a training step
    gates = F.relu(router.gate(hidden).float())
    num_tokens, num_experts, k = gates.shape[0], router.num_experts, 2
    f = (gates > 0).float().sum(0) * num_experts / (k * num_tokens)
    expected = router.l1_coeff * (gates * f).sum(-1).mean() / len(routers)
    assert routing.aux_loss is not None
    torch.testing.assert_close(routing.aux_loss, expected)
    print(
        f"PASS aux loss = lambda * mean_t sum_e f_e gate / L: {float(expected):.3e}; "
        f"f = {[round(v, 2) for v in f.tolist()]}"
    )

    model.zero_grad(set_to_none=True)
    loss = lm_loss(model, input_ids)
    loss.backward()
    grad_lm = router.gate.weight.grad
    assert grad_lm is not None and float(grad_lm.abs().sum()) > 0
    # The aux loss alone (lambda raised so it's visible) also reaches the gate
    model.zero_grad(set_to_none=True)
    saved = router.l1_coeff.clone()
    router.l1_coeff.fill_(1.0)
    routing = router(hidden, None)
    router.active_hist.zero_()
    assert routing.aux_loss is not None
    routing.aux_loss.backward()
    grad_aux = router.gate.weight.grad
    assert grad_aux is not None and float(grad_aux.abs().sum()) > 0
    router.l1_coeff.copy_(saved)
    model.zero_grad(set_to_none=True)
    for r in routers:
        r.active_hist.zero_()
    print("PASS the gate gets gradients from the LM loss and from the L1 term")


def check_eval_counts_nothing(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    model.eval()
    with torch.no_grad():
        router = relu_routers(model)[0]
        routing = router(torch.randn(16, router.hidden_size, device=input_ids.device), None)
        lm_loss(model, input_ids)
    assert routing.aux_loss is None
    assert all(float(r.active_hist.sum()) == 0 for r in relu_routers(model))
    print("PASS eval-mode forwards count nothing and add no aux loss")


def check_lambda_update(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    routers = relu_routers(model)
    num_tokens = input_ids.numel()
    model.train()
    lm_loss(model, input_ids)
    for r in routers:
        assert float(r.active_hist.sum()) == num_tokens, float(r.active_hist.sum())
    counts = torch.arange(routers[0].num_experts + 1, device=input_ids.device)
    hists = torch.stack([r.active_hist for r in routers])
    active = float((hists * counts).sum() / (hists.sum() * routers[0].num_experts))
    target = routers[0].num_experts_per_tok / routers[0].num_experts
    before = float(routers[0].l1_coeff)
    model.after_optimizer_step()
    alpha = routers[0].alpha
    expected = before * (alpha if active > target else 1 / alpha)
    for r in routers:
        assert abs(float(r.l1_coeff) - expected) <= 1e-6 * expected, (
            float(r.l1_coeff),
            expected,
        )
        assert float(r.active_hist.sum()) == 0, "active_hist not reset"
    print(
        f"PASS lambda {before:.3e} -> {expected:.3e} in every layer (active "
        f"{active:.3f} vs target {target:.3f})"
    )

    # Fewer than k active: lambda must fall. Force every token to 1 active expert
    for r in routers:
        r.active_hist.zero_()
        r.active_hist[1] = 100.0
    before = float(routers[0].l1_coeff)
    model.after_optimizer_step()
    assert all(abs(float(r.l1_coeff) - before / alpha) < 1e-6 * before for r in routers)
    print(f"PASS below the target lambda falls: {before:.3e} -> {before / alpha:.3e}")

    values = [r.log_values() for r in routers]
    assert "all_active_frac_02" in values[-1] and "all_active_frac_02" not in values[0]
    total = sum(float(values[-1][f"all_active_frac_{c:02d}"]) for c in range(9))
    assert abs(total - 1) < 1e-5, total
    assert all(float(r.log_hist.sum()) == 0 for r in routers), "log_hist not reset"
    print(
        "PASS log_values: "
        + ", ".join(f"{k}={float(v):.3f}" for k, v in values[0].items())
    )


def check_checkpoint(path: Path, device: torch.device) -> None:
    from safetensors.torch import load_file

    resume = torch.load(path / "resume.pt", map_location="cpu")["model"]
    weights = load_file(str(path / MOE_WEIGHTS_FILE))
    keys = sorted(key for key in resume if key.endswith("router.l1_coeff"))
    assert keys, "no l1_coeff in resume.pt"
    config = json.loads((path / "config.json").read_text())
    initial = config["router_options"].get("lambda_init", 1e-8)
    values = {float(resume[key]) for key in keys}
    assert len(values) == 1, f"layers disagree: {values}"
    assert values.pop() != initial, "l1_coeff never updated"
    for key in keys:
        torch.testing.assert_close(weights[key], resume[key], rtol=0, atol=0)
    print(
        f"PASS {len(keys)} l1_coeff buffers, all {float(resume[keys[0]]):.4e}, match "
        f"{MOE_WEIGHTS_FILE}"
    )
    model = LlamaCausalLM(ScalingLlamaConfig.from_dict(config)).to(device)
    load_unique_state_dict(model, path / MOE_WEIGHTS_FILE, device)
    buffers = dict(model.named_buffers())
    for key in keys:
        torch.testing.assert_close(buffers[key].cpu(), resume[key], rtol=0, atol=0)
    print("PASS a model built from config.json loads the same l1_coeff")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="a D2 run's step-N directory")
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = build(small_config(), device)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)

    check_routing(model, device)
    check_dense_equivalence(device)
    check_aux_loss(model, input_ids)
    check_eval_counts_nothing(model, input_ids)
    check_lambda_update(model, input_ids)
    check_capture_override(model, input_ids)
    if arguments.checkpoint is not None:
        check_checkpoint(arguments.checkpoint, device)
    print("all checks passed")


if __name__ == "__main__":
    main()
