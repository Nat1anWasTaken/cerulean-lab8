"""
B2's checks: LossFreeBiasRouter with score="sqrt_softplus" (DeepSeek-V4's affinity).
Run on a compute node (one GPU), like src/check_moe.py:

    python -m src.check_moe_b2 [--checkpoint RUN_DIR/step-N]

1. sqrt_softplus matches sqrt(log(1 + e^z)) in float64, is positive everywhere, keeps
   growing past where sigmoid saturates, and has a finite gradient even for logits
   far below softplus's fp32 underflow (z < -103), where an unclamped sqrt gives NaN.
2. The router built with score="sqrt_softplus" uses it: its scores are
   sqrt_softplus(logits), its weights are the selected scores renormalized.
3. B1's shared checks (bias update, gradients, capture/override; with --checkpoint the
   checkpoint's bias) on a small model with this router.

Each check prints PASS or raises.
"""

import argparse
from pathlib import Path

import torch

from .check_moe import (
    check_bias_update,
    check_capture_override,
    check_checkpoint,
    routers,
    small_config,
)
from .model import LlamaCausalLM
from .moe import sqrt_softplus


def check_score_function(device: torch.device) -> None:
    z = torch.linspace(-50, 50, 1001, device=device, dtype=torch.float32)
    reference = torch.log1p(torch.exp(z.double())).sqrt().float()
    torch.testing.assert_close(sqrt_softplus(z), reference, rtol=1e-6, atol=1e-12)
    assert bool((sqrt_softplus(z) > 0).all()), "a score is not positive"
    print("PASS sqrt_softplus == sqrt(log(1 + e^z)) and > 0 on [-50, 50]")

    # Unbounded where sigmoid saturates: sigmoid(10) and sigmoid(20) are both ~1
    big = torch.tensor([10.0, 20.0, 40.0], device=device)
    scores = sqrt_softplus(big)
    assert bool((scores.diff() > 0).all()), scores
    torch.testing.assert_close(scores, big.sqrt(), rtol=1e-4, atol=0)
    print(f"PASS grows like sqrt(z): {scores.tolist()} at z = {big.tolist()}")

    # Gradients stay finite at extreme logits, including the underflow region
    extreme = torch.tensor(
        [-1e4, -200.0, -104.0, -50.0, 0.0, 50.0, 1e4], device=device, requires_grad=True
    )
    # Only some of them "selected", like the gather in combine_weights
    (sqrt_softplus(extreme) * torch.tensor([0, 0, 1, 1, 1, 1, 1.0], device=device)).sum().backward()
    assert extreme.grad is not None
    assert bool(torch.isfinite(extreme.grad).all()), extreme.grad
    unclamped = extreme.detach().clone().requires_grad_(True)
    torch.nn.functional.softplus(unclamped).sqrt().sum().backward()
    print(
        f"PASS finite gradient at extreme logits {extreme.grad.tolist()} "
        f"(unclamped sqrt gives {unclamped.grad.tolist()})"
    )


def check_router_uses_score(model: LlamaCausalLM, device: torch.device) -> None:
    router = routers(model)[0]
    assert router.score_name == "sqrt_softplus", router.score_name
    hidden = torch.randn(64, router.hidden_size, device=device)
    model.eval()
    with torch.no_grad():
        routing = router(hidden, None)
    assert routing.logits is not None and routing.scores is not None
    torch.testing.assert_close(routing.scores, sqrt_softplus(routing.logits))
    selected = routing.scores.gather(1, routing.expert_index)
    torch.testing.assert_close(routing.weight, selected / selected.sum(-1, keepdim=True))
    torch.testing.assert_close(
        routing.weight.sum(-1), torch.ones(64, device=device), rtol=0, atol=1e-6
    )
    print(f"PASS router: {router.extra_repr()}; scores = sqrt_softplus(logits)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="a B2 run's step-N directory")
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    check_score_function(device)

    config = small_config()
    config.router_options = {"score": "sqrt_softplus", "bias_rate": 1e-2}
    model = LlamaCausalLM(config).to(device)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)

    check_router_uses_score(model, device)
    check_bias_update(model, input_ids)
    check_capture_override(model, input_ids)
    if arguments.checkpoint is not None:
        check_checkpoint(arguments.checkpoint, device)
    print("all checks passed")


if __name__ == "__main__":
    main()
