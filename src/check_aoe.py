"""
Checks of R2's Autonomy-of-Experts block (src/aoe.py). Run on a compute node (one GPU),
as src/check_moe.py:

    python -m src.check_aoe [--checkpoint RUN_DIR/step-N]

1. The block's output equals a per-token reference built from the plain expert modules:
   norms of x A_e, softmax, top-k of softmax + bias, renormalized weights, and
   sum_s w_s * down(silu(x A B) * up(x)) + shared(x). In fp32, then also under autocast.
2. Every expert's gate_down gets a gradient, including experts no token selected
   (through the norm softmax), the router has no parameters, and the bias update runs
   as in B1.
3. The init: gate_down std sigma, gate_proj std 1/sqrt(r); the optimizer puts the
   gate_proj matrices in a Muon group of fan_in r with B1's weight decay (m_in = 1).
4. capture_routing / override_routing replay the loss exactly.
5. active_parameters and the total parameter count at the S scale for r = 64/128/256.
6. bias_on="logits" (the layer-0 collapse fix): output == reference, a bias in norm
   units overrides a one-hot softmax, weights are softmax(norms[index]); the default
   bias_on="scores" routes exactly as B1's forward; top1_score is logged and reset.
7. With --checkpoint: the checkpoint rebuilds from its config.json with the AoE block,
   loads, and its expert_bias is trained.

Each check prints PASS or raises.
"""

import argparse
import json
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812

from .aoe import AutonomyOfExpertsBlock, AutonomyOfExpertsRouter, LowRankSwiGLU
from .check_moe import lm_loss, small_config
from .checkpoint import MOE_WEIGHTS_FILE, load_unique_state_dict
from .flops import active_parameters, training_flops_per_token
from .model import LlamaCausalLM, ScalingLlamaConfig
from .moe import (
    LossFreeBiasRouter,
    SwiGLU,
    capture_routing,
    moe_blocks,
    override_routing,
)
from .optimizer import build_muon_adamw
from .trainer import autocast


def aoe_config(rank: int = 16, bias_on: str = "scores") -> ScalingLlamaConfig:
    config = small_config()
    config.router = "autonomy_of_experts"
    config.router_options = {"rank": rank, "bias_rate": 1e-2, "bias_on": bias_on}
    return config


def reference(block: AutonomyOfExpertsBlock, x: torch.Tensor) -> torch.Tensor:
    """The block's output token by token, from the plain modules: [N, d] -> [N, d]"""
    router = cast(AutonomyOfExpertsRouter, block.router)
    experts = [cast(LowRankSwiGLU, e) for e in block.experts]
    norms = torch.stack(
        [e.gate_down(x).float().norm(dim=-1) for e in experts], dim=-1
    )  # [N, E]
    probs = norms.softmax(dim=-1)
    # bias_on="scores": B1's selection on the softmax; "logits": AoE's, on the norms
    selected_on = norms if router.bias_on == "logits" else probs
    index = (selected_on + router.expert_bias).topk(router.num_experts_per_tok).indices
    out = []
    for t in range(x.shape[0]):
        if router.bias_on == "logits":
            weights = norms[t, index[t]].softmax(dim=-1)
        else:
            chosen = probs[t, index[t]]
            weights = chosen / chosen.sum()
        y = sum(w * experts[int(e)](x[t]).float() for w, e in zip(weights, index[t]))
        out.append(y)
    result = torch.stack(out)
    assert block.shared_experts is not None
    return result + cast(SwiGLU, block.shared_experts)(x).float()


def check_forward(model: LlamaCausalLM, device: torch.device) -> None:
    block = cast(AutonomyOfExpertsBlock, moe_blocks(model)[0])
    router = cast(AutonomyOfExpertsRouter, block.router)
    assert not list(router.parameters()), "the AoE router must have no parameters"
    router.expert_bias.copy_(torch.randn_like(router.expert_bias) * 0.01)
    x = torch.randn(1, 96, block.experts[0].gate_down.in_features, device=device)
    block.eval()
    with torch.no_grad():
        got = block(x).reshape(96, -1).float()
        want = reference(block, x.reshape(96, -1))
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
        print("PASS fp32 block output == per-token reference (bias included)")
        with autocast(device):
            got_bf16 = block(x).reshape(96, -1).float()
        error = float((got_bf16 - want).abs().max() / want.abs().max())
        assert error < 5e-2, error
        print(f"PASS autocast block output close to reference: rel max err {error:.4f}")
    router.expert_bias.zero_()


def nonzero_output_init(model: LlamaCausalLM) -> None:
    """The output projections start at zero (muP); give them weights so the block's
    output, and the checks comparing it, are not trivially 0"""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)


def check_logit_bias(device: torch.device) -> None:
    """
    bias_on="logits" (the layer-0 collapse fix): the block matches the reference, and
    with one expert's norm far above the rest (softmax one-hot, as in the collapse) a
    bias in the norms' units still moves its tokens elsewhere, with weights that are
    softmax(norms[index]) and not ~0. Also: bias_on="scores" routes exactly as B1's
    LossFreeBiasRouter.forward, and top1_score is logged and reset
    """
    torch.manual_seed(1)
    model = LlamaCausalLM(aoe_config(bias_on="logits")).to(device)
    nonzero_output_init(model)
    check_forward(model, device)

    block = cast(AutonomyOfExpertsBlock, moe_blocks(model)[0])
    router = cast(AutonomyOfExpertsRouter, block.router)
    norms = torch.rand(64, router.num_experts, device=device) * 5
    norms[:, 0] += 50.0  # expert 0 dominates: softmax(norms) is one-hot
    router.eval()
    routing = router(norms, None)
    assert bool((routing.expert_index == 0).any(-1).all()), "no bias: 0 always picked"
    router.expert_bias.zero_()
    router.expert_bias[0] = -60.0
    routing = router(norms, None)
    assert not bool((routing.expert_index == 0).any()), "bias did not move expert 0"
    want = norms.gather(1, routing.expert_index).softmax(dim=-1)
    torch.testing.assert_close(routing.weight, want)
    assert float(routing.weight.min()) > 1e-3, "weights underflowed"
    router.expert_bias.zero_()
    print("PASS bias_on='logits': a bias in norm units overrides a one-hot softmax, "
          "weights = softmax of the selected norms")

    old = LlamaCausalLM(aoe_config(bias_on="scores")).to(device)
    old_router = cast(AutonomyOfExpertsRouter, moe_blocks(old)[0].router)
    old_router.expert_bias.copy_(torch.randn_like(old_router.expert_bias) * 0.3)
    old_router.eval()
    norms = torch.rand(64, old_router.num_experts, device=device) * 5
    got = old_router(norms, None)
    want_routing = LossFreeBiasRouter.forward(old_router, norms, None)
    assert torch.equal(got.expert_index, want_routing.expert_index)
    assert torch.equal(got.weight, want_routing.weight)
    print("PASS bias_on='scores' (default) routes exactly as B1's forward")

    old_router.train()
    old_router.top1_sums.zero_()
    old_router(norms, None)
    values = old_router.log_values()
    want_top1 = norms.softmax(-1).max(-1).values.mean()
    torch.testing.assert_close(values["top1_score"], want_top1)
    assert float(old_router.top1_sums.abs().sum()) == 0, "top1 sums not reset"
    old_router.step_load.zero_()
    print(f"PASS top1_score logged ({float(want_top1):.4f}) and reset")

    # aux_loss_coef: AoE's Eq. 6 on the norms, attached to the backward; it reaches
    # gate_down through softmax(norms) and pushes the overloaded expert's norm down
    torch.manual_seed(2)
    config = aoe_config(bias_on="logits")
    config.router_options["aux_loss_coef"] = 0.5
    aux_model = LlamaCausalLM(config).to(device)
    aux_router = cast(AutonomyOfExpertsRouter, moe_blocks(aux_model)[0].router)
    aux_router.train()
    norms_value = torch.rand(64, aux_router.num_experts, device=device) * 5
    norms_value[:, 0] += 3.0
    norms = norms_value.clone().requires_grad_()
    routing = aux_router(norms, None)
    assert routing.aux_loss is not None
    probs = norms_value.softmax(-1)
    load = torch.bincount(routing.expert_index.reshape(-1), minlength=probs.shape[1])
    want_balance = probs.shape[1] * (load / (64 * routing.expert_index.shape[1]) * probs.mean(0)).sum()
    torch.testing.assert_close(routing.aux_loss, 0.5 * want_balance)
    routing.aux_loss.backward()
    assert norms.grad is not None
    assert float(norms.grad[:, 0].mean()) > 0, "aux loss must push expert 0's norm down"
    assert float(aux_router.log_values()["balance_loss"]) > 1.0
    print(f"PASS aux_loss_coef: E * sum f P = {float(want_balance):.3f} (> 1, expert 0 "
          "overloaded), its gradient lowers the overloaded expert's norm")


def check_gradients(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    model.train()
    loss = lm_loss(model, input_ids)
    loss.backward()
    for block in moe_blocks(model):
        for index, expert in enumerate(block.experts):
            expert = cast(LowRankSwiGLU, expert)
            for name in ("gate_down", "gate_proj", "up_proj", "down_proj"):
                grad = getattr(expert, name).weight.grad
                assert grad is not None and float(grad.abs().sum()) > 0, (
                    f"L{block.layer_idx} expert {index} {name} got no gradient"
                )
    print("PASS every expert's gate_down/gate_proj/up_proj/down_proj gets a gradient")

    # Through the norms alone: an expert no token selects still gets a gate_down
    # gradient, from the softmax over all E norms
    block = cast(AutonomyOfExpertsBlock, moe_blocks(model)[0])
    router = cast(AutonomyOfExpertsRouter, block.router)
    model.zero_grad(set_to_none=True)
    router.step_load.zero_()
    router.expert_bias.zero_()
    router.expert_bias[-1] = -100.0
    loss = lm_loss(model, input_ids)
    loss.backward()
    last = cast(LowRankSwiGLU, block.experts[-1])
    assert float(router.step_load[-1]) == 0, "expert never selected was selected"
    assert last.gate_proj.weight.grad is not None
    assert float(last.gate_proj.weight.grad.abs().sum()) == 0
    assert last.gate_down.weight.grad is not None
    assert float(last.gate_down.weight.grad.abs().sum()) > 0
    print("PASS an unselected expert's gate_down learns through its norm only")

    load = router.step_load.clone()
    before = router.expert_bias.clone()
    model.after_optimizer_step()
    expected = before + router.bias_rate * torch.sign(load.mean() - load)
    torch.testing.assert_close(router.expert_bias, expected, rtol=0, atol=0)
    print("PASS loss-free bias update as in B1")
    for r in (cast(AutonomyOfExpertsRouter, b.router) for b in moe_blocks(model)):
        r.expert_bias.zero_()
    model.zero_grad(set_to_none=True)


def check_init_and_optimizer(device: torch.device) -> None:
    config = aoe_config(rank=32)
    model = LlamaCausalLM(config).to(device)
    expert = cast(LowRankSwiGLU, moe_blocks(model)[0].experts[0])
    sigma = config.initializer_range
    std_down = float(expert.gate_down.weight.std())
    std_gate = float(expert.gate_proj.weight.std())
    assert abs(std_down / sigma - 1) < 0.06, std_down
    assert abs(std_gate * 32**0.5 - 1) < 0.06, std_gate
    print(f"PASS init std gate_down {std_down:.4f} (sigma {sigma}), "
          f"gate_proj {std_gate:.4f} (1/sqrt(32) = {32**-0.5:.4f})")

    optimizer = build_muon_adamw(
        model, 0.02, 3e-3, 0.1, 0.1, (0.9, 0.95), compile=False
    )
    muon = optimizer.optimizers[0]  # ty: ignore[unresolved-attribute]
    groups = {g["name"]: g for g in muon.param_groups}
    group = groups["muon_fan_in_32"]
    gate_ids = {id(cast(LowRankSwiGLU, e).gate_proj.weight)
                for b in moe_blocks(model) for e in b.experts}
    assert {id(p) for p in group["params"]} == gate_ids
    assert group["weight_decay"] == 0.1, group["weight_decay"]
    print(f"PASS Muon groups {sorted(groups)}; fan_in 32 holds every gate_proj, wd 0.1")


def check_capture_override(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    model.eval()
    with torch.no_grad():
        plain = lm_loss(model, input_ids)
        with capture_routing(model) as routings:
            captured = lm_loss(model, input_ids)
        first = {layer: records[0] for layer, records in routings.items()}
        with override_routing(model, first):
            replayed = lm_loss(model, input_ids)
    assert float(plain) == float(captured) == float(replayed)
    logits = first[0].logits
    assert logits is not None and bool((logits > 0).all())
    print(f"PASS capture/replay reproduce the loss {float(plain):.6f}; "
          f"layer 0 norms mean {float(logits.mean()):.3f}")


def check_s_scale() -> None:
    import train

    for rank in (None, 64, 128, 256):
        size = train.MODEL_SIZES["S"]
        base = train.MODEL_SIZES["150M"]
        moe = {
            "num_experts": 32, "num_experts_per_tok": 4, "num_shared_experts": 1,
            "moe_intermediate_size": 512,
            "router": "autonomy_of_experts" if rank else "lossfree_bias",
            "router_options": {"rank": rank} if rank else {},
        }
        config = train.build_model_config(size, base, 10.0, 4096, 0, 1, moe=moe)
        with torch.device("meta"):
            model = LlamaCausalLM(config)
        total = sum(p.numel() for p in model.parameters())
        active = active_parameters(config)
        flops = training_flops_per_token(config, 4096)
        name = f"r={rank}" if rank else "B1"
        print(f"{name}: total {total:,} active {active:,} "
              f"train FLOPs/token {flops / 1e9:.4f} G")


def check_checkpoint(path: Path, device: torch.device) -> None:
    config = ScalingLlamaConfig.from_dict(json.loads((path / "config.json").read_text()))
    model = LlamaCausalLM(config).to(device)
    assert all(isinstance(b, AutonomyOfExpertsBlock) for b in moe_blocks(model))
    load_unique_state_dict(model, path / MOE_WEIGHTS_FILE, device)
    biases = [b.router.expert_bias for b in moe_blocks(model)]
    assert any(float(b.abs().max()) > 0 for b in biases), "bias never updated"
    model.set_attn_implementation("sdpa")
    input_ids = torch.randint(0, config.vocab_size, (2, 256), device=device)
    with torch.no_grad():
        loss = lm_loss(model, input_ids)
    print(f"PASS {path} rebuilds as AoE (rank {config.router_options['rank']}), "
          f"loads, bias std L0 {float(biases[0].std()):.4f}, random-token loss "
          f"{float(loss):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    arguments = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    model = LlamaCausalLM(aoe_config()).to(device)
    model.set_attn_implementation("sdpa")
    nonzero_output_init(model)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)

    check_forward(model, device)
    check_gradients(model, input_ids)
    check_capture_override(model, input_ids)
    check_logit_bias(device)
    check_init_and_optimizer(device)
    check_s_scale()
    if arguments.checkpoint is not None:
        check_checkpoint(arguments.checkpoint, device)
    print("all checks passed")


if __name__ == "__main__":
    main()
