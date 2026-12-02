"""
Checks of D1's router (DefaultMoERouter, --router default_moe) that a training run's
metrics can't show, next to src/check_moe.py's checks of the shared machinery. Run
them on a compute node (one GPU), e.g. on GB200:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:30:00 --output=logs/%x-%j.out \
        --job-name=check-default-moe --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen \
            python -m src.check_default_moe'

    python -m src.check_default_moe [--checkpoint RUN_DIR/step-N]

1. The forward value is B1's: the same weights give the same loss, logits and routing.
2. The defaults are the EMA of the paper's Eq. 10, updated in training forwards only,
   from each expert's mean output over the tokens routed to it.
3. The router gradient is dense: B1's unselected scores get exactly 0 gradient, D1's
   get one, and the custom backward equals the explicit straight-through form
   y + (D - D.detach()), D = default_weight @ defaults.
4. With --checkpoint: the checkpoint's expert_output_ema (resume.pt and
   moe_model.safetensors) is trained (nonzero), the same in both files, and loads
   back into a model built from its config.json (plus check_moe's bias checks).

Each check prints PASS or raises.
"""

import argparse
import copy
import json
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from . import moe
from .check_moe import check_checkpoint, lm_loss, small_config
from .checkpoint import MOE_WEIGHTS_FILE, load_unique_state_dict
from .model import LlamaCausalLM, ScalingLlamaConfig
from .moe import DefaultMoERouter, Routing, moe_blocks, routing_hook

DECAY = 0.9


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


def d1_routers(model: LlamaCausalLM) -> list[DefaultMoERouter]:
    return [cast(DefaultMoERouter, block.router) for block in moe_blocks(model)]


def capture_scores(model: LlamaCausalLM) -> tuple[list[Routing], object]:
    """A routing hook that keeps each layer's live Routing, scores retaining grad"""
    records: list[Routing] = []

    def hook(block: moe.MoEFeedForward, routing: Routing) -> Routing:
        assert routing.scores is not None
        routing.scores.retain_grad()
        records.append(routing)
        return routing

    return records, routing_hook(model, hook)


def check_forward_matches_b1(
    b1: LlamaCausalLM, d1: LlamaCausalLM, input_ids: Tensor
) -> None:
    b1.train()
    d1.train()
    with torch.no_grad():
        loss_b1 = lm_loss(b1, input_ids)
        loss_d1 = lm_loss(d1, input_ids)
    assert float(loss_b1) == float(loss_d1), (float(loss_b1), float(loss_d1))
    print(f"PASS training forward equals B1's: loss {float(loss_d1):.6f}")
    b1.eval()
    d1.eval()
    with torch.no_grad():
        assert float(lm_loss(b1, input_ids)) == float(lm_loss(d1, input_ids))
    print("PASS eval forward equals B1's")


def check_ema_update(d1: LlamaCausalLM, input_ids: Tensor) -> None:
    router = d1_routers(d1)[0]
    block = moe_blocks(d1)[0]
    for r in d1_routers(d1):
        r.expert_output_ema.zero_()

    # Eval forwards leave the defaults alone
    d1.eval()
    with torch.no_grad():
        lm_loss(d1, input_ids)
    assert all(float(r.expert_output_ema.abs().sum()) == 0 for r in d1_routers(d1))
    print("PASS eval-mode forward leaves the defaults at zero")

    # One training forward: default[e] = (1 - decay) * mean expert_e output over the
    # tokens routed to e, rebuilt here from the block's input and routing
    inputs: list[Tensor] = []
    handle = block.register_forward_pre_hook(lambda m, a: inputs.append(a[0]))
    records, hook = capture_scores(d1)
    d1.train()
    with hook:
        loss = lm_loss(d1, input_ids)
    handle.remove()
    flat = inputs[0].reshape(-1, inputs[0].shape[-1])
    index = records[0].expert_index
    expected = torch.zeros_like(router.expert_output_ema)
    routed = torch.zeros(router.num_experts, dtype=torch.bool, device=flat.device)
    with torch.no_grad(), torch.autocast(flat.device.type, dtype=torch.bfloat16):
        for e in range(router.num_experts):
            tokens = (index == e).any(dim=-1)
            if bool(tokens.any()):
                routed[e] = True
                expected[e] = (1 - DECAY) * block.experts[e](flat[tokens]).float().mean(
                    0
                )
    torch.testing.assert_close(router.expert_output_ema, expected, rtol=2e-2, atol=2e-4)
    assert bool(routed.any())
    print(
        f"PASS one training forward sets default = (1 - decay) * mean output "
        f"({int(routed.sum())} routed experts, norm "
        f"{float(router.expert_output_ema.norm(dim=-1).mean()):.4f})"
    )

    # A second one: decay * old + (1 - decay) * new mean, unrouted experts unchanged
    before = router.expert_output_ema.clone()
    loss.backward()
    d1.zero_grad(set_to_none=True)
    with torch.no_grad():
        lm_loss(d1, input_ids)  # no grad: no defaults wanted, EMA unchanged
    torch.testing.assert_close(router.expert_output_ema, before, rtol=0, atol=0)
    print("PASS a no_grad training forward leaves the defaults alone")
    lm_loss(d1, input_ids)
    # same tokens, same weights -> same batch mean m = before / (1 - decay)
    mean = before / (1 - DECAY)
    torch.testing.assert_close(
        router.expert_output_ema,
        torch.where(routed.unsqueeze(-1), DECAY * before + (1 - DECAY) * mean, before),
        rtol=1e-4,
        atol=1e-6,
    )
    print("PASS second forward: default = decay * old + (1 - decay) * batch mean")


def check_dense_gradient(
    b1: LlamaCausalLM, d1: LlamaCausalLM, input_ids: Tensor
) -> None:
    b1.train()
    d1.train()

    def unselected_grad(model: LlamaCausalLM) -> tuple[float, float, Routing]:
        records, hook = capture_scores(model)
        with hook:
            lm_loss(model, input_ids).backward()
        routing = records[0]
        assert routing.scores is not None and routing.scores.grad is not None
        grad = routing.scores.grad
        selected = torch.zeros_like(grad, dtype=torch.bool)
        selected.scatter_(1, routing.expert_index, True)
        return (
            float(grad[~selected].abs().max()),
            float(grad[selected].abs().max()),
            routing,
        )

    b1_unsel, b1_sel, _ = unselected_grad(b1)
    assert b1_unsel == 0.0 and b1_sel > 0, (b1_unsel, b1_sel)
    print(f"PASS B1: unselected scores get 0 gradient (selected up to {b1_sel:.2e})")

    d1_unsel, d1_sel, routing = unselected_grad(d1)
    assert d1_unsel > 0, "D1's unselected scores got no gradient"
    assert routing.default_weight is not None
    print(
        f"PASS D1: unselected scores get a gradient (up to {d1_unsel:.2e}; "
        f"selected up to {d1_sel:.2e})"
    )

    # The custom backward against the explicit straight-through form, from the same
    # state (the EMA is part of it: restore it before each run)
    state = {k: v.clone() for k, v in d1.state_dict().items()}

    def gate_grads() -> list[Tensor]:
        d1.load_state_dict(state)
        d1.zero_grad(set_to_none=True)
        lm_loss(d1, input_ids).backward()
        return [cast(Tensor, r.gate.weight.grad).clone() for r in d1_routers(d1)]

    custom = gate_grads()
    original = moe.attach_default_gradient

    def explicit(output: Tensor, weight: Tensor, defaults: Tensor) -> Tensor:
        dense = (weight @ defaults).to(output.dtype)
        return output + (dense - dense.detach())

    moe.attach_default_gradient = explicit
    try:
        reference = gate_grads()
    finally:
        moe.attach_default_gradient = original
    for a, b in zip(custom, reference, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-2, atol=1e-5)
    print("PASS custom backward == explicit y + (D - D.detach()) gate gradients")

    # And the default term changes the gate gradient vs B1 (same weights)
    d1.load_state_dict(state)
    b1.zero_grad(set_to_none=True)
    lm_loss(b1, input_ids).backward()
    diff = max(
        float((a - cast(Tensor, rb.gate.weight.grad)).abs().max())
        for a, rb in zip(custom, [b.router for b in moe_blocks(b1)], strict=True)
    )
    assert diff > 0
    print(f"PASS D1's gate gradient differs from B1's (max abs diff {diff:.2e})")
    b1.zero_grad(set_to_none=True)
    d1.zero_grad(set_to_none=True)


def check_ema_checkpoint(path: Path, device: torch.device) -> None:
    from safetensors.torch import load_file

    resume = torch.load(path / "resume.pt", map_location="cpu")["model"]
    weights = load_file(str(path / MOE_WEIGHTS_FILE))
    keys = sorted(k for k in resume if k.endswith("router.expert_output_ema"))
    assert keys, "no expert_output_ema in resume.pt"
    for key in keys:
        assert float(resume[key].abs().max()) > 0, f"{key} is all zero"
        torch.testing.assert_close(weights[key], resume[key], rtol=0, atol=0)
    config = ScalingLlamaConfig.from_dict(
        json.loads((path / "config.json").read_text())
    )
    model = LlamaCausalLM(config).to(device)
    load_unique_state_dict(model, path / MOE_WEIGHTS_FILE, device)
    buffers = dict(model.named_buffers())
    for key in keys:
        torch.testing.assert_close(buffers[key].cpu(), resume[key], rtol=0, atol=0)
    norms = resume[keys[0]].norm(dim=-1)
    print(
        f"PASS {len(keys)} expert_output_ema buffers in resume.pt match "
        f"{MOE_WEIGHTS_FILE} and load back; {keys[0]} norms "
        f"{float(norms.min()):.3f}..{float(norms.max()):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="a D1 run's step-N directory")
    arguments = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    b1 = build("lossfree_bias", {"bias_rate": 1e-2}, device)
    d1 = build("default_moe", {"bias_rate": 1e-2, "ema_decay": DECAY}, device)
    missing, unexpected = d1.load_state_dict(b1.state_dict(), strict=False)
    assert not unexpected and all(k.endswith("expert_output_ema") for k in missing)
    b1_copy = copy.deepcopy(b1)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)

    check_forward_matches_b1(b1_copy, d1, input_ids)
    check_ema_update(d1, input_ids)
    check_dense_gradient(b1_copy, d1, input_ids)
    if arguments.checkpoint is not None:
        check_checkpoint(arguments.checkpoint, device)
        check_ema_checkpoint(arguments.checkpoint, device)
    print("all checks passed")


if __name__ == "__main__":
    main()
