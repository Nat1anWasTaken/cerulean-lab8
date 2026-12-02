"""
Checks of B0's router (SoftmaxAuxLossRouter, --router softmax_auxloss) that a training
run's metrics can't show. Run them on a compute node (one GPU), as src.check_moe:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:30:00 --output=logs/%x-%j.out \
        --job-name=check-moe-b0 --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen python -m src.check_moe_b0'

    python -m src.check_moe_b0 [--checkpoint RUN_DIR/step-N] [--snapshot RUN_DIR/weights-step-N]

1. Routing: the top-k of the softmax over all experts, weights the selected
   probabilities unrenormalized, no expert_bias buffer anywhere.
2. The aux loss is aux_loss_coef * E * sum_i f_i P_i with f_i = slots / (k N), equals
   exactly the coefficient when every probability is 1/E, and exists in training mode
   only.
3. Its gradient: a block's backward adds num_tokens * aux_loss's gradient to the gate
   (attach_aux_loss), and nothing else changes.
4. log_values averages the balance term over the forwards since the last log and
   resets.
5. capture_routing / override_routing work as for B1 (src.check_moe's check).
6. With --checkpoint / --snapshot: the checkpoint holds no expert_bias and loads into a
   model built from its config (strictly), and routes every layer.

Each check prints PASS or raises.
"""

import argparse
import json
from pathlib import Path
from typing import cast

import torch

from .check_moe import check_capture_override, lm_loss, small_config
from .model import LlamaCausalLM
from .moe import SoftmaxAuxLossRouter, capture_routing, moe_blocks


def routers(model: LlamaCausalLM) -> list[SoftmaxAuxLossRouter]:
    return [cast(SoftmaxAuxLossRouter, block.router) for block in moe_blocks(model)]


def check_routing(model: LlamaCausalLM, device: torch.device) -> None:
    router = routers(model)[0]
    assert not any("expert_bias" in name for name, _ in model.named_buffers())
    assert not any(k.endswith("expert_bias") for k in model.state_dict())
    hidden = torch.randn(64, router.hidden_size, device=device)
    model.eval()
    with torch.no_grad():
        routing = router(hidden, None)
    assert routing.aux_loss is None, "aux loss in eval mode"
    assert routing.logits is not None and routing.scores is not None
    probs = routing.logits.softmax(dim=-1)
    torch.testing.assert_close(routing.scores, probs)
    expected = probs.topk(router.num_experts_per_tok, dim=-1)
    assert torch.equal(routing.expert_index, expected.indices)
    torch.testing.assert_close(routing.weight, expected.values, rtol=0, atol=0)
    sums = routing.weight.sum(dim=-1)
    assert bool((sums < 1).all()), "weights look renormalized"
    print(
        f"PASS top-{router.num_experts_per_tok} of softmax over {router.num_experts}, "
        f"weights unrenormalized (sum per token {float(sums.min()):.3f}.."
        f"{float(sums.max()):.3f}), no expert_bias"
    )


def check_aux_loss(model: LlamaCausalLM, device: torch.device) -> None:
    router = routers(model)[0]
    num_experts, k = router.num_experts, router.num_experts_per_tok
    hidden = torch.randn(64, router.hidden_size, device=device)
    model.train()
    routing = router(hidden, None)
    assert routing.aux_loss is not None and routing.scores is not None
    counts = torch.zeros(num_experts, device=device)
    for e in routing.expert_index.reshape(-1).tolist():
        counts[e] += 1
    f = counts / (k * hidden.shape[0])
    p = routing.scores.mean(dim=0)
    expected = router.aux_loss_coef * num_experts * (f * p).sum()
    torch.testing.assert_close(routing.aux_loss, expected)
    print(
        f"PASS aux_loss = coef * E * sum f P = {float(routing.aux_loss):.6f} "
        f"(coef {router.aux_loss_coef}, balance {float(expected) / router.aux_loss_coef:.4f})"
    )

    # Uniform probabilities (a zero gate): the balance term is exactly 1 whatever the
    # tie-broken selection is, so the aux loss is the coefficient
    saved = router.gate.weight.detach().clone()
    with torch.no_grad():
        router.gate.weight.zero_()
    routing = router(hidden, None)
    assert routing.aux_loss is not None
    torch.testing.assert_close(
        routing.aux_loss, torch.tensor(router.aux_loss_coef, device=device)
    )
    with torch.no_grad():
        router.gate.weight.copy_(saved)
    print("PASS uniform probabilities give aux_loss == coef (balance term 1)")
    router.balance_sums.zero_()


def check_aux_gradient(model: LlamaCausalLM, device: torch.device) -> None:
    """The block's backward must add exactly num_tokens * d(aux_loss)/d(gate) to the
    gate's gradient: the block output is multiplied by 0, so only the aux term remains"""
    block = moe_blocks(model)[0]
    router = cast(SoftmaxAuxLossRouter, block.router)
    model.train()
    x = torch.randn(2, 32, router.hidden_size, device=device)
    model.zero_grad(set_to_none=True)
    (block(x) * 0).sum().backward()
    got = router.gate.weight.grad
    assert got is not None
    got = got.clone()
    model.zero_grad(set_to_none=True)

    routing = router(x.reshape(-1, router.hidden_size), None)
    assert routing.aux_loss is not None
    (expected,) = torch.autograd.grad(
        routing.aux_loss * x.shape[0] * x.shape[1], router.gate.weight
    )
    torch.testing.assert_close(got, expected)
    assert float(got.abs().sum()) > 0
    print(
        f"PASS backward adds N * grad(aux_loss) to the gate (|grad| "
        f"{float(got.abs().sum()):.3e})"
    )

    # Eval mode / no_grad: no aux loss attached, nothing counted
    router.balance_sums.zero_()
    model.eval()
    with torch.no_grad():
        lm_loss(model, torch.randint(0, 1024, (2, 64), device=device))
    assert all(float(r.balance_sums.sum()) == 0 for r in routers(model))
    print("PASS eval-mode forward adds no aux loss and logs nothing")


def check_log_values(model: LlamaCausalLM, device: torch.device) -> None:
    router = routers(model)[0]
    router.balance_sums.zero_()
    model.train()
    hidden = torch.randn(64, router.hidden_size, device=device)
    balances = []
    for _ in range(3):
        routing = router(hidden + torch.randn_like(hidden), None)
        assert routing.aux_loss is not None
        balances.append(float(routing.aux_loss) / router.aux_loss_coef)
    values = router.log_values()
    mean = sum(balances) / len(balances)
    assert abs(float(values["balance_loss"]) - mean) < 1e-5, (values, balances)
    assert (
        abs(float(values["aux_loss"]) - router.aux_loss_coef * mean) < 1e-7
    ), values
    assert float(router.balance_sums.abs().sum()) == 0, "not reset"
    router.after_optimizer_step()  # a no-op, and must not fail without a bias
    print(f"PASS log_values: mean balance {mean:.4f} over 3 forwards, then reset")
    model.zero_grad(set_to_none=True)


def check_checkpoint(path: Path, device: torch.device) -> None:
    from .eval_checkpoint import load_checkpoint_model

    if (path / "resume.pt").exists():
        resume = torch.load(path / "resume.pt", map_location="cpu")["model"]
        assert not any(k.endswith("expert_bias") for k in resume), "bias in resume.pt"
    config = json.loads((path / "config.json").read_text())
    assert config["router"] == "softmax_auxloss", config["router"]
    # Strict load of every weight and persistent buffer
    model = load_checkpoint_model(path, device)
    model.set_attn_implementation("sdpa")
    input_ids = torch.randint(0, model.config.vocab_size, (2, 256), device=device)
    with torch.no_grad(), capture_routing(model) as routings:
        loss = lm_loss(model, input_ids)
    layers = len(model.model.layers)
    assert len(routings) == layers
    load = torch.bincount(
        routings[0][0].expert_index.reshape(-1), minlength=model.config.num_experts
    )
    print(
        f"PASS {path.name}: no expert_bias, router options {config['router_options']}, "
        f"loads strictly, loss {float(loss):.3f}, layer 0 load min/max "
        f"{int(load.min())}/{int(load.max())}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--snapshot", type=Path, action="append", default=[])
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    config = small_config()
    config.router = "softmax_auxloss"
    config.router_options = {"aux_loss_coef": 1e-2}
    model = LlamaCausalLM(config).to(device)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
            # A random gate, so the routing isn't tied at init
            if name.endswith("router.gate.weight"):
                parameter.normal_(std=0.05)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)

    check_routing(model, device)
    check_aux_loss(model, device)
    check_aux_gradient(model, device)
    check_log_values(model, device)
    check_capture_override(model, input_ids)
    for path in [*arguments.checkpoint, *arguments.snapshot]:
        check_checkpoint(path, device)
    print("all checks passed")


if __name__ == "__main__":
    main()
