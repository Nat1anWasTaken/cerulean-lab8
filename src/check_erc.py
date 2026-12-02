"""
Checks of R1's ERC loss router (ERCLossRouter, --router erc_loss) and of
MoEFeedForward's Router.expert_loss hook. Run them on a compute node (one GPU), e.g.
on GB200 with an aarch64 uv first on PATH:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:20:00 --output=logs/%x-%j.out \
        --job-name=check-erc --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen python -m src.check_erc'

1. erc_loss matches a loop over the paper's eq. 3, and is 0 when every diagonal
   entry beats its row and column by 1 / alpha.
2. proxy_tokens: every coordinate's factor lies in [1 - eps_i, 1 + eps_i], eps_i half
   the distance to the nearest other row over the row's norm, and each proxy stays
   nearest to its own row.
3. The hook leaves B1 unchanged: lossfree_bias returns no expert loss, and an
   erc_loss model with erc_weight 0 gives B1's loss and gradients exactly. The two
   models' state dicts have the same keys, so an R1 checkpoint loads as B1's.
4. With erc_weight > 0 the gradients differ from B1's by exactly num_tokens *
   erc_weight * the gradient of each layer's ERC loss (attach_aux_loss's scale),
   in the gate and the experts' gate_proj and nowhere else; routing is unchanged.
5. Eval-mode forwards under no_grad don't compute the loss; a few optimizer steps on
   the ERC loss alone drive it down, and the log values are finite.

Each check prints PASS or raises.
"""

from typing import cast

import torch

from . import moe
from .check_moe import lm_loss, small_config
from .model import LlamaCausalLM
from .moe import (
    ERCLossRouter,
    LossFreeBiasRouter,
    capture_routing,
    erc_loss,
    expert_activation_norms,
    moe_blocks,
    proxy_tokens,
)


def check_loss_formula(device: torch.device) -> None:
    n = 6
    norms = torch.rand(n, n, device=device) * 2
    for alpha in (0.0, 0.5, 1.0):
        expected = torch.zeros((), device=device)
        for i in range(n):
            for j in range(n):
                if j == i:
                    continue
                expected = expected + (norms[i, j] - alpha * norms[i, i]).clamp(min=0)
                expected = expected + (norms[j, i] - alpha * norms[i, i]).clamp(min=0)
        torch.testing.assert_close(erc_loss(norms, alpha), expected / n**2)
    coupled = torch.full((n, n), 0.4, device=device).fill_diagonal_(1.0)
    assert float(erc_loss(coupled, 0.5)) == 0.0
    assert float(erc_loss(coupled, 0.3)) > 0.0
    print("PASS erc_loss equals the paper's double sum; 0 once diagonals dominate")


def check_proxies(device: torch.device) -> None:
    weight = torch.randn(32, 768, device=device) * 0.02
    nearest = (
        torch.cdist(weight, weight)
        .masked_fill(torch.eye(32, dtype=torch.bool, device=device), torch.inf)
        .amin(dim=1)
    )
    eps = nearest / (2 * weight.norm(dim=1))
    for _ in range(20):
        proxies = proxy_tokens(weight)
        factor = proxies / weight
        assert bool((factor >= 1 - eps[:, None] - 1e-5).all())
        assert bool((factor <= 1 + eps[:, None] + 1e-5).all())
        own = torch.cdist(proxies, weight).argmin(dim=1)
        assert bool((own == torch.arange(32, device=device)).all()), "proxy left cluster"
    print(
        f"PASS proxy noise within 1 +- eps (eps {float(eps.min()):.3f}.."
        f"{float(eps.max()):.3f}), every proxy nearest to its own row"
    )


def build(router: str, options: dict, device: torch.device) -> LlamaCausalLM:
    config = small_config()
    config.router = router
    config.router_options = options
    torch.manual_seed(0)
    model = LlamaCausalLM(config).to(device)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
    return model


def grads(model: LlamaCausalLM, input_ids: torch.Tensor) -> tuple[float, dict]:
    model.train()
    model.zero_grad(set_to_none=True)
    loss = lm_loss(model, input_ids)
    loss.backward()
    result = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    for router in model._routers:
        cast(LossFreeBiasRouter, router).step_load.zero_()
    return float(loss), result


def check_hook(device: torch.device, input_ids: torch.Tensor) -> None:
    b1 = build("lossfree_bias", {"bias_rate": 1e-2}, device)
    assert all(block.router.expert_loss([]) is None for block in moe_blocks(b1))
    r1_zero = build("erc_loss", {"bias_rate": 1e-2, "erc_weight": 0.0}, device)
    assert set(b1.state_dict()) == set(r1_zero.state_dict()), "state dict keys differ"
    r1_zero.load_state_dict(b1.state_dict())

    loss_b1, grads_b1 = grads(b1, input_ids)
    loss_zero, grads_zero = grads(r1_zero, input_ids)
    assert loss_b1 == loss_zero, (loss_b1, loss_zero)
    assert set(grads_b1) == set(grads_zero)
    for name, grad in grads_b1.items():
        torch.testing.assert_close(grads_zero[name], grad, rtol=0, atol=0)
    print(f"PASS B1 has no expert loss; erc_weight 0 reproduces B1 (loss {loss_b1:.6f})")
    print("PASS R1 and B1 state dicts have the same keys (R1 checkpoints load as B1)")

    # A fixed perturbation, so the reference gradient sees the same proxies
    weight = 0.1
    r1 = build("erc_loss", {"bias_rate": 1e-2, "erc_weight": weight}, device)
    r1.load_state_dict(b1.state_dict())
    scales = {
        block.layer_idx: 1 + 0.05 * (2 * torch.rand_like(block.router.gate.weight) - 1)
        for block in moe_blocks(r1)
    }
    original = moe.proxy_tokens
    current: list[int] = []

    def fixed_proxies(router_weight: torch.Tensor) -> torch.Tensor:
        return router_weight * scales[current.pop(0)]

    moe.proxy_tokens = fixed_proxies
    try:
        current.extend(sorted(scales))
        with capture_routing(r1) as routings_r1:
            loss_r1, grads_r1 = grads(r1, input_ids)
    finally:
        moe.proxy_tokens = original
    with capture_routing(b1) as routings_b1:
        grads(b1, input_ids)
    assert loss_r1 == loss_b1, "the ERC loss changed the LM loss"
    for layer, records in routings_b1.items():
        assert torch.equal(records[0].expert_index, routings_r1[layer][0].expert_index)
        assert torch.equal(records[0].weight, routings_r1[layer][0].weight)

    expected = {}
    for block in moe_blocks(r1):
        router = cast(ERCLossRouter, block.router)
        gate = router.gate.weight.detach().float().requires_grad_()
        experts = [cast(moe.SwiGLU, e) for e in block.experts]
        gate_proj = [e.gate_proj.weight.detach().float().requires_grad_() for e in experts]
        norms = expert_activation_norms(
            gate * scales[block.layer_idx], torch.stack(gate_proj)
        )
        reference = input_ids.numel() * weight * erc_loss(norms, router.erc_alpha)
        reference.backward()
        prefix = f"model.layers.{block.layer_idx}.mlp"
        expected[f"{prefix}.router.gate.weight"] = gate.grad
        for index, parameter in enumerate(gate_proj):
            expected[f"{prefix}.experts.{index}.gate_proj.weight"] = parameter.grad
    for name, grad in grads_r1.items():
        difference = grad - grads_b1[name]
        if name in expected:
            torch.testing.assert_close(difference, expected[name], rtol=1e-4, atol=1e-6)
        else:
            torch.testing.assert_close(difference, torch.zeros_like(grad), rtol=0, atol=0)
    print(
        f"PASS erc_weight {weight}: same loss and routing as B1; gradients differ by "
        f"num_tokens * weight * dERC in {len(expected)} tensors (gate, gate_proj) only"
    )


def check_training(device: torch.device, input_ids: torch.Tensor) -> None:
    model = build("erc_loss", {"bias_rate": 1e-2, "erc_weight": 1.0}, device)
    routers = [cast(ERCLossRouter, block.router) for block in moe_blocks(model)]

    # Eval under no_grad doesn't touch clean_norms (the loss isn't computed)
    model.eval()
    with torch.no_grad():
        lm_loss(model, input_ids)
    assert all(float(r.clean_norms.abs().sum()) == 0 for r in routers)
    print("PASS eval-mode forward computes no ERC loss")

    # Adam on the gates and gate_proj only; at erc_weight 1 the ERC term (scaled by
    # num_tokens) dominates their gradient
    parameters = [p for r in routers for p in r.parameters()] + [
        cast(moe.SwiGLU, e).gate_proj.weight
        for block in moe_blocks(model)
        for e in block.experts
    ]
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    model.train()
    history = []
    for _ in range(50):
        optimizer.zero_grad(set_to_none=True)
        lm_loss(model, input_ids).backward()
        optimizer.step()
        history.append(float(routers[0].log_values()["erc_loss"]))
        for r in routers:
            r.step_load.zero_()
    values = routers[0].log_values()
    assert all(bool(torch.isfinite(v)) for v in values.values()), values
    assert history[-1] < 0.5 * history[0], history
    print(
        f"PASS 50 steps: layer 0 clean ERC loss {history[0]:.4f} -> {history[-1]:.4f}; "
        + ", ".join(f"{k} {float(v):.3f}" for k, v in sorted(values.items()))
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)
    check_loss_formula(device)
    check_proxies(device)
    check_hook(device, input_ids)
    check_training(device, input_ids)
    print("all checks passed")


if __name__ == "__main__":
    main()
