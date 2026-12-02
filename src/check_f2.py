"""
Checks of F2's frozen random router (FrozenRandomRouter, --router frozen_lossfree_bias).
Run them on a compute node (one GPU), as src.check_moe:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:30:00 --output=logs/%x-%j.out \
        --job-name=check-f2 --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen python -m src.check_f2'

    python -m src.check_f2 [--checkpoint RUN_DIR/step-N ...]

1. The model's init draws every gate from N(0, init_std^2) (not the muP init the other
   linears get), the gate has requires_grad False, and build_muon_adamw leaves it out.
2. A training step: the gate gets no gradient and an optimizer step leaves it
   bit-identical, while the other weights move and the loss-free bias still updates.
3. With --checkpoint (repeatable, a run's step-N or weights-step-N directories): every
   gate weight is bit-identical across them (moe_model.safetensors, and resume.pt where
   there is one), while the expert biases differ.

Each check prints PASS or raises.
"""

import argparse
from pathlib import Path

import torch

from .check_moe import lm_loss, routers, small_config
from .checkpoint import MOE_WEIGHTS_FILE
from .model import LlamaCausalLM
from .moe import FrozenRandomRouter
from .optimizer import build_muon_adamw


def check_init(init_std: float, device: torch.device) -> LlamaCausalLM:
    config = small_config()
    config.router = "frozen_lossfree_bias"
    config.router_options = {"bias_rate": 1e-2, "init_std": init_std}
    model = LlamaCausalLM(config).to(device)
    model.set_attn_implementation("sdpa")
    for router in routers(model):
        assert isinstance(router, FrozenRandomRouter)
        weight = router.gate.weight
        assert not weight.requires_grad, "gate is trainable"
        std = float(weight.std())
        # 8 x 128 = 1024 draws: the sample std is within a few % of init_std
        assert abs(std / init_std - 1) < 0.1, (std, init_std)
    print(f"PASS init_std {init_std}: every gate has std ~{init_std}, frozen")
    return model


def check_step(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    optimizer = build_muon_adamw(
        model,
        muon_lr=0.02,
        adamw_lr=3e-3,
        muon_weight_decay=0.1,
        adamw_weight_decay=0.1,
        adamw_betas=(0.9, 0.95),
        compile=False,
    )
    in_optimizer = {id(p) for group in optimizer.param_groups for p in group["params"]}
    gates = [router.gate.weight for router in routers(model)]
    assert all(id(gate) not in in_optimizer for gate in gates), "gate in optimizer"
    print("PASS no gate weight is in any optimizer param group")

    # Nonzero residual branches, so the routing reaches the loss (the init zeroes
    # every down_proj)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
    gates_before = [gate.detach().clone() for gate in gates]
    expert = routers(model)[0]
    experts_before = model.model.layers[0].mlp.experts[0].up_proj.weight.detach().clone()
    bias_before = expert.expert_bias.clone()

    model.train()
    losses = []
    for _ in range(3):
        loss = lm_loss(model, input_ids)
        loss.backward()
        assert all(gate.grad is None for gate in gates), "gate got a gradient"
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model.after_optimizer_step()
        losses.append(float(loss))
    for before, gate in zip(gates_before, gates, strict=True):
        assert torch.equal(before, gate), "gate changed"
    up = model.model.layers[0].mlp.experts[0].up_proj.weight
    assert not torch.equal(experts_before, up), "experts did not train"
    assert not torch.equal(bias_before, expert.expert_bias), "bias did not move"
    print(
        f"PASS 3 steps: gates bit-identical, experts trained, bias moved "
        f"(layer 0 bias {expert.expert_bias.tolist()}), loss {losses}"
    )


def gate_tensors(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """(gate weights, expert biases) from a checkpoint's moe_model.safetensors,
    checked against its resume.pt when it has one"""
    from safetensors.torch import load_file

    weights = load_file(str(path / MOE_WEIGHTS_FILE))
    gates = {k: v for k, v in weights.items() if k.endswith("router.gate.weight")}
    biases = {k: v for k, v in weights.items() if k.endswith("router.expert_bias")}
    assert gates and biases, f"{path}: no router tensors"
    if (path / "resume.pt").exists():
        resume = torch.load(path / "resume.pt", map_location="cpu")["model"]
        for key, gate in gates.items():
            assert torch.equal(resume[key].cpu(), gate), f"{path}: {key} differs"
    return gates, biases


def check_checkpoints(paths: list[Path]) -> None:
    first_gates, first_biases = gate_tensors(paths[0])
    for path in paths[1:]:
        gates, biases = gate_tensors(path)
        assert gates.keys() == first_gates.keys()
        for key, gate in gates.items():
            assert torch.equal(gate, first_gates[key]), f"{path}: {key} changed"
        moved = sum(
            not torch.equal(biases[key], first_biases[key]) for key in biases
        )
        print(
            f"PASS {path.name}: {len(gates)} gate weights bit-identical to "
            f"{paths[0].name}; {moved}/{len(biases)} expert biases differ"
        )
    key = sorted(first_gates)[0]
    print(f"{key}: std {float(first_gates[key].float().std()):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="a F2 run's step-N or weights-step-N directory (repeatable, in step order)",
    )
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for init_std in (0.02, 0.1, 1.0):
        torch.manual_seed(0)
        model = check_init(init_std, device)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)
    check_step(model, input_ids)
    if arguments.checkpoint:
        check_checkpoints(arguments.checkpoint)
    print("all checks passed")


if __name__ == "__main__":
    main()
