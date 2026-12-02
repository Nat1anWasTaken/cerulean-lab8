"""
Checks of A2's NullExpertRouter (src/moe.py, --router null_experts). Run them on a
compute node (one GPU), as src/check_moe.py:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:30:00 --output=logs/%x-%j.out \
        --job-name=check-null-experts --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen python -m src.check_null_experts'

    python -m src.check_null_experts [--checkpoint RUN_DIR/step-N]

1. The default k for n = 4, 8, 16 null experts (E = 32, 4 real per token): 5, 5, 6.
2. Routing: null picks are empty slots (-1), every token keeps k - n .. k real experts,
   the weights are the selected (real and null) scores renormalized over all k, and
   null_bias moves the real count to its two ends.
3. Statistics: count_load's real load leaves the nulls out and its histogram agrees
   with it; an eval-mode forward counts nothing; the gate, null rows included, gets a
   gradient; expert_bias follows B1's rule on the real load and null_bias the sign of
   (real per token - target); RoutingStats' experts_per_token and log_values'
   real_k_mean are the same number.
4. capture_routing / override_routing replay the loss exactly.
5. With --checkpoint: null_bias and expert_bias are in the checkpoint, trained, and
   load back into a model built from its config.json.

Each check prints PASS or raises.
"""

import argparse
import json
from pathlib import Path
from typing import cast

import torch

from .check_moe import lm_loss
from .checkpoint import MOE_WEIGHTS_FILE, load_unique_state_dict
from .model import LlamaCausalLM, ScalingLlamaConfig
from .moe import (
    NullExpertRouter,
    RoutingStats,
    capture_routing,
    moe_blocks,
    override_routing,
)

NUM_EXPERTS = 8
NUM_NULL = 4


def small_config(**router_options: object) -> ScalingLlamaConfig:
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
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=2,
        num_shared_experts=1,
        moe_intermediate_size=64,
        router="null_experts",
        router_options={"bias_rate": 1e-2, "num_null": NUM_NULL, **router_options},
    )


def routers(model: LlamaCausalLM) -> list[NullExpertRouter]:
    return [cast(NullExpertRouter, block.router) for block in moe_blocks(model)]


def check_default_k() -> None:
    config = ScalingLlamaConfig(
        vocab_size=1024,
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=32,
        num_experts_per_tok=4,
        moe_intermediate_size=32,
        router="null_experts",
    )
    ks = {}
    for n in (4, 8, 16):
        config.router_options = {"num_null": n}
        router = NullExpertRouter(config, 0, num_null=n)
        ks[n] = router.num_experts_per_tok
        assert router.gate.weight.shape == (32 + n, 64)
        assert router.null_target == 4
    assert ks == {4: 5, 8: 5, 16: 6}, ks
    print(f"PASS default k by n (E=32, 4 real per token): {ks}")


def check_routing(model: LlamaCausalLM, device: torch.device) -> None:
    router = routers(model)[0]
    k, n = router.num_experts_per_tok, router.num_null
    assert k == 3, k  # ceil(2 * 12 / 8)
    hidden = torch.randn(512, router.hidden_size, device=device)
    model.eval()
    with torch.no_grad():
        routing = router(hidden, None)
        index = router.select(router.score(router.router_logits(hidden, None)))
    assert routing.expert_index.shape == (512, k)
    assert routing.scores is not None and routing.scores.shape == (512, NUM_EXPERTS + n)
    assert routing.logits is not None and routing.logits.shape == (512, NUM_EXPERTS)
    null = index >= NUM_EXPERTS
    assert bool(null.any()), "no token picked a null expert"
    assert bool(((routing.expert_index == -1) == null).all()), "nulls not emptied"
    assert bool((routing.expert_index[~null] == index[~null]).all())
    real = (~null).sum(dim=-1)
    assert int(real.min()) >= max(k - n, 0) and int(real.max()) <= k
    selected = routing.scores.gather(1, index)
    torch.testing.assert_close(
        routing.weight, selected / selected.sum(dim=-1, keepdim=True)
    )
    real_weight = torch.where(null, 0.0, routing.weight).sum(dim=-1)
    assert bool((real_weight <= 1 + 1e-6).all())
    print(
        f"PASS null picks are empty slots; real experts per token "
        f"{int(real.min())}..{int(real.max())} (mean {float(real.float().mean()):.3f}) "
        f"of k={k}; weights renormalized over real and null picks"
    )

    # null_bias steers the real count to its ends
    with torch.no_grad():
        router.null_bias.fill_(100.0)
        high = router(hidden, None)
        router.null_bias.fill_(-100.0)
        low = router(hidden, None)
        router.null_bias.zero_()
    real_high = (high.expert_index >= 0).sum(dim=-1)
    real_low = (low.expert_index >= 0).sum(dim=-1)
    assert bool((real_high == max(k - n, 0)).all()), real_high.unique()
    assert bool((real_low == k).all()), real_low.unique()
    print(f"PASS null_bias +100 -> {max(k - n, 0)} real experts, -100 -> {k}")

    # An all-null token's routed output is 0: only the shared expert remains
    block = moe_blocks(model)[0]
    with torch.no_grad():
        routed, load = block.routed_experts(
            hidden, high.expert_index, high.weight.to(hidden.dtype)
        )
    if k - n <= 0:
        assert float(routed.abs().max()) == 0 and int(load.sum()) == 0
        print("PASS all-null tokens get a zero routed output and no load")


def check_statistics(
    model: LlamaCausalLM, input_ids: torch.Tensor, stats: RoutingStats
) -> None:
    router = routers(model)[0]
    k = router.num_experts_per_tok
    num_tokens = input_ids.numel()

    model.eval()
    with torch.no_grad():
        lm_loss(model, input_ids)
    assert all(float(r.step_load.sum()) == 0 for r in routers(model)), "eval counted"
    print("PASS eval-mode forward counts no load")

    model.train()
    with capture_routing(model) as routings:
        loss = lm_loss(model, input_ids)
    for layer, r in enumerate(routers(model)):
        load = r.step_load[:NUM_EXPERTS]
        hist = r.step_load[NUM_EXPERTS:]
        captured = routings[layer][0].expert_index
        real = (captured >= 0).sum(dim=-1)
        expected_load = torch.zeros(NUM_EXPERTS, device=load.device)
        expected_load.scatter_add_(
            0, captured[captured >= 0], torch.ones_like(captured[captured >= 0], dtype=torch.float32)
        )
        torch.testing.assert_close(load, expected_load, rtol=0, atol=0)
        expected_hist = torch.bincount(real, minlength=k + 1).float()
        torch.testing.assert_close(hist, expected_hist, rtol=0, atol=0)
        assert float(hist.sum()) == num_tokens
    print(
        f"PASS count_load: real load excludes nulls, histogram of real experts per "
        f"token {routers(model)[0].step_load[NUM_EXPERTS:].tolist()} over {num_tokens} tokens"
    )

    loss.backward()
    grad = router.gate.weight.grad
    assert grad is not None
    assert float(grad[:NUM_EXPERTS].abs().sum()) > 0, "real gate rows got no gradient"
    assert float(grad[NUM_EXPERTS:].abs().sum()) > 0, "null gate rows got no gradient"
    assert not router.null_bias.requires_grad and not router.expert_bias.requires_grad
    print("PASS real and null gate rows get gradients; the biases are buffers")
    model.zero_grad(set_to_none=True)

    step = router.step_load.clone()
    load, hist = step[:NUM_EXPERTS], step[NUM_EXPERTS:]
    real_mean = float((hist * torch.arange(k + 1, device=hist.device)).sum() / hist.sum())
    before_bias, before_null = router.expert_bias.clone(), router.null_bias.clone()
    model.after_optimizer_step()
    torch.testing.assert_close(
        router.expert_bias,
        before_bias + router.bias_rate * torch.sign(load.mean() - load),
        rtol=0,
        atol=0,
    )
    sign = (real_mean > router.null_target) - (real_mean < router.null_target)
    torch.testing.assert_close(
        router.null_bias, before_null + router.null_rate * sign, rtol=0, atol=0
    )
    assert float(router.step_load.abs().sum()) == 0, "step_load not reset"
    print(
        f"PASS bias updates: real per token {real_mean:.3f} vs target "
        f"{router.null_target} -> null_bias {float(router.null_bias):+.4f}; "
        f"expert_bias B1's rule on the real load"
    )

    # An all-zero step (no training forward) moves neither bias
    before_bias, before_null = router.expert_bias.clone(), router.null_bias.clone()
    model.after_optimizer_step()
    assert torch.equal(router.expert_bias, before_bias)
    assert torch.equal(router.null_bias, before_null)
    print("PASS a step without training tokens leaves both biases")

    values = stats.collect()
    metrics = stats.to_metrics(values.tolist())
    for layer in range(len(routers(model))):
        prefix = f"moe/L{layer:02d}"
        torch.testing.assert_close(
            metrics[f"{prefix}/experts_per_token"], metrics[f"{prefix}/real_k_mean"]
        )
        fracs = sum(metrics[f"{prefix}/real_k_frac_{j}"] for j in range(k + 1))
        assert abs(fracs - 1) < 1e-5, fracs
    assert float(router.real_count_hist.sum()) == 0, "histogram not reset"
    print(
        "PASS log_values: real_k_mean == experts_per_token, fractions sum to 1, "
        f"reset after a log: { {key: round(v, 4) for key, v in metrics.items() if key.startswith('moe/L00/')} }"
    )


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
    print(f"PASS capture and replay reproduce the loss: {float(plain):.6f}")


def check_checkpoint(path: Path, device: torch.device) -> None:
    from safetensors.torch import load_file

    resume = torch.load(path / "resume.pt", map_location="cpu")["model"]
    weights = load_file(str(path / MOE_WEIGHTS_FILE))
    keys = sorted(
        key for key in resume if key.endswith(("router.null_bias", "router.expert_bias"))
    )
    nulls = [key for key in keys if key.endswith("null_bias")]
    assert nulls, "no null_bias in resume.pt"
    for key in keys:
        assert float(resume[key].abs().max()) > 0, f"{key} never updated"
        torch.testing.assert_close(weights[key], resume[key], rtol=0, atol=0)
    print(
        f"PASS {len(nulls)} null_bias and {len(keys) - len(nulls)} expert_bias in "
        f"resume.pt match {MOE_WEIGHTS_FILE}; null_bias by layer "
        f"{[round(float(resume[key]), 4) for key in nulls]}"
    )
    config = ScalingLlamaConfig.from_dict(json.loads((path / "config.json").read_text()))
    model = LlamaCausalLM(config).to(device)
    load_unique_state_dict(model, path / MOE_WEIGHTS_FILE, device)
    buffers = dict(model.named_buffers())
    for key in keys:
        torch.testing.assert_close(buffers[key].cpu(), resume[key], rtol=0, atol=0)
    print(f"PASS a model built from config.json loads them: {routers(model)[0]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="an A2 run's step-N directory")
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    check_default_k()
    model = LlamaCausalLM(small_config()).to(device)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
    stats = RoutingStats.for_model(model)
    assert stats is not None
    input_ids = torch.randint(0, 1024, (4, 128), device=device)

    check_routing(model, device)
    check_statistics(model, input_ids, stats)
    check_capture_override(model, input_ids)
    if arguments.checkpoint is not None:
        check_checkpoint(arguments.checkpoint, device)
    print("all checks passed")


if __name__ == "__main__":
    main()
