"""
Checks of O1's router (lossfree_bias_adamw) that a training run's metrics can't show.
Run them on a compute node (one GPU), like src.check_moe:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:20:00 --output=logs/%x-%j.out \
        --job-name=check-o1 --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen python -m src.check_o1'

1. Optimizer placement: with lossfree_bias_adamw every gate weight (and nothing else)
   is in the AdamW param group adamw_router, with the router's lr and weight decay and
   the run's betas; no gate is in a Muon group. With lossfree_bias (B1) every gate is
   still in a Muon group and there is no adamw_router group.
2. The update: one optimizer step moves each gate exactly as a separate
   torch.optim.AdamW with the same settings does, from the same gradient.
3. Routing is B1's: built from the same seed, lossfree_bias_adamw and lossfree_bias
   give the same loss and the same expert choices.

Each check prints PASS or raises.
"""

import copy

import torch
from torch.optim import AdamW

from .check_moe import lm_loss, small_config
from .model import LlamaCausalLM
from .moe import LossFreeBiasAdamWRouter, capture_routing, moe_blocks
from .optimizer import build_muon_adamw

LR = 1e-2
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.99)
EPS = 1e-12


def build(router: str, options: dict, device: torch.device) -> LlamaCausalLM:
    torch.manual_seed(0)
    config = small_config()
    config.router = router
    config.router_options = options
    model = LlamaCausalLM(config).to(device)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
    return model


def optimizer_for(model: LlamaCausalLM) -> torch.optim.Optimizer:
    return build_muon_adamw(
        model,
        muon_lr=0.02,
        adamw_lr=3e-3,
        muon_weight_decay=0.015,
        adamw_weight_decay=WEIGHT_DECAY,
        adamw_betas=BETAS,
        adamw_eps=EPS,
        compile=False,
    )


def gates(model: LlamaCausalLM) -> list[torch.nn.Parameter]:
    return [block.router.gate.weight for block in moe_blocks(model)]


def check_placement(device: torch.device) -> None:
    model = build("lossfree_bias_adamw", {"bias_rate": 1e-2, "lr": LR}, device)
    assert all(isinstance(b.router, LossFreeBiasAdamWRouter) for b in moe_blocks(model))
    optimizer = optimizer_for(model)
    groups = {group["name"]: group for group in optimizer.param_groups}
    gate_ids = {id(p) for p in gates(model)}
    router_group = groups["adamw_router"]
    assert {id(p) for p in router_group["params"]} == gate_ids, "adamw_router != gates"
    assert router_group["lr"] == LR, router_group["lr"]
    assert router_group["weight_decay"] == WEIGHT_DECAY, router_group["weight_decay"]
    assert tuple(router_group["betas"]) == BETAS, router_group["betas"]
    for name, group in groups.items():
        if name.startswith("muon"):
            assert not gate_ids & {id(p) for p in group["params"]}, f"gate in {name}"

    b1 = build("lossfree_bias", {"bias_rate": 1e-2}, device)
    b1_groups = {group["name"]: group for group in optimizer_for(b1).param_groups}
    assert "adamw_router" not in b1_groups
    muon_ids = {
        id(p)
        for name, group in b1_groups.items()
        if name.startswith("muon")
        for p in group["params"]
    }
    assert {id(p) for p in gates(b1)} <= muon_ids, "B1's gates left Muon"
    print(
        f"PASS placement: {len(gate_ids)} gates in adamw_router "
        f"(lr {LR}, wd {WEIGHT_DECAY}, betas {BETAS}); B1's gates stay on Muon"
    )


def check_update(device: torch.device, input_ids: torch.Tensor) -> None:
    model = build("lossfree_bias_adamw", {"bias_rate": 1e-2, "lr": LR}, device)
    optimizer = optimizer_for(model)
    lm_loss(model, input_ids).backward()

    references = [g.detach().clone().requires_grad_(True) for g in gates(model)]
    for reference, gate in zip(references, gates(model), strict=True):
        assert gate.grad is not None and gate.grad.abs().sum() > 0, "gate has no grad"
        reference.grad = gate.grad.detach().clone()
    reference_optimizer = AdamW(
        references, lr=LR, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY
    )
    before = [g.detach().clone() for g in gates(model)]
    optimizer.step()
    reference_optimizer.step()
    for index, (gate, reference, old) in enumerate(
        zip(gates(model), references, before, strict=True)
    ):
        moved = (gate - old).norm().item()
        error = (gate - reference).abs().max().item()
        assert moved > 0, f"gate {index} didn't move"
        assert error < 1e-6, f"gate {index} differs from torch AdamW by {error}"
    print(f"PASS update: every gate's step equals torch.optim.AdamW's (lr {LR})")


def check_same_routing(device: torch.device, input_ids: torch.Tensor) -> None:
    o1 = build("lossfree_bias_adamw", {"bias_rate": 1e-2, "lr": LR}, device)
    b1 = build("lossfree_bias", {"bias_rate": 1e-2}, device)
    b1.load_state_dict(copy.deepcopy(o1.state_dict()))
    with torch.no_grad():
        with capture_routing(o1) as o1_routing:
            o1_loss = lm_loss(o1, input_ids)
        with capture_routing(b1) as b1_routing:
            b1_loss = lm_loss(b1, input_ids)
    assert o1_loss.item() == b1_loss.item(), (o1_loss.item(), b1_loss.item())
    for layer in o1_routing:
        for a, b in zip(o1_routing[layer], b1_routing[layer], strict=True):
            assert torch.equal(a.expert_index, b.expert_index)
            assert torch.equal(a.weight, b.weight)
    print(f"PASS same routing as B1: loss {o1_loss.item():.6f}, same experts and weights")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)
    check_placement(device)
    check_update(device, input_ids)
    check_same_routing(device, input_ids)
    print("all checks passed")


if __name__ == "__main__":
    main()
