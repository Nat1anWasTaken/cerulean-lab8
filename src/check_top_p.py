"""
Checks of A1's top-p router (TopPRouter, --router top_p) that a training run's metrics
can't show. Run them on a compute node (one GPU), e.g. on GB200:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:30:00 --output=logs/%x-%j.out \
        --job-name=check-top-p --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen python -m src.check_top_p'

1. Selection against a reference loop: per token, sort experts by probs + bias, keep
   the smallest prefix whose unbiased probability reaches p, at most S; weights are the
   selected probabilities (and their renormalization with renormalize=True).
2. Bias only orders: a large bias on expert 0 puts it in every token's set, and the
   weights stay the unbiased probabilities.
3. Load counts filled slots only (no -1), eval forwards count nothing, the gate gets a
   gradient, and the bias update is B1's.
4. The full model trains a step with empty slots, and capture/replay reproduces the
   loss; the experts-per-token distribution sums to 1 and matches the routing.

Each check prints PASS or raises.
"""

from typing import cast

import torch

from .check_moe import lm_loss, small_config
from .model import LlamaCausalLM
from .moe import TopPRouter, capture_routing, moe_blocks, override_routing


def reference(probs: torch.Tensor, bias: torch.Tensor, p: float, cap: int):
    """Per-token loop: the expert sets and weights top-p should give"""
    sets, weights = [], []
    for row in probs.tolist():
        order = sorted(range(len(row)), key=lambda e: -(row[e] + float(bias[e])))
        chosen, mass = [], 0.0
        for e in order[:cap]:
            if mass >= p:
                break
            chosen.append(e)
            mass += row[e]
        sets.append(chosen)
        weights.append([row[e] for e in chosen])
    return sets, weights


def routers(model: LlamaCausalLM) -> list[TopPRouter]:
    return [cast(TopPRouter, block.router) for block in moe_blocks(model)]


def check_selection(router: TopPRouter, device: torch.device) -> None:
    router.eval()
    for p in (0.1, 0.5, 0.9, 1.0):
        router.top_p = p
        # A spread of sharp and flat tokens: logits at several temperatures
        hidden = torch.randn(256, router.hidden_size, device=device)
        hidden *= torch.logspace(-2, 1, 256, device=device).unsqueeze(-1)
        router.expert_bias.normal_(std=0.02)
        with torch.no_grad():
            routing = router(hidden, None)
        assert routing.scores is not None
        sets, weights = reference(
            routing.scores.cpu(), router.expert_bias.cpu(), p, router.max_experts
        )
        index = routing.expert_index.cpu()
        weight = routing.weight.cpu()
        sizes = []
        for t, (chosen, w) in enumerate(zip(sets, weights, strict=True)):
            k = len(chosen)
            sizes.append(k)
            assert index[t, :k].tolist() == chosen, (t, index[t].tolist(), chosen)
            assert bool((index[t, k:] == -1).all()), index[t].tolist()
            torch.testing.assert_close(weight[t, :k], torch.tensor(w))
            assert bool((weight[t, k:] == 0).all())
        sizes_t = torch.tensor(sizes, dtype=torch.float32)
        print(
            f"PASS p={p}: matches the reference loop; experts per token "
            f"min {int(sizes_t.min())} mean {float(sizes_t.mean()):.2f} "
            f"max {int(sizes_t.max())}"
        )
    router.expert_bias.zero_()

    router.renormalize = True
    router.top_p = 0.5
    with torch.no_grad():
        routing = router(hidden, None)
    sums = routing.weight.sum(dim=-1)
    torch.testing.assert_close(sums, torch.ones_like(sums))
    print("PASS renormalize=True: weights sum to 1")
    router.renormalize = False

    router.expert_bias[0] = 100.0
    with torch.no_grad():
        routing = router(hidden, None)
    assert bool((routing.expert_index[:, 0] == 0).all()), "bias did not order"
    assert routing.scores is not None
    torch.testing.assert_close(routing.weight[:, 0], routing.scores[:, 0])
    print("PASS bias puts expert 0 first; its weight is the unbiased probability")
    router.expert_bias.zero_()


def check_training(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    model.eval()
    with torch.no_grad():
        lm_loss(model, input_ids)
    assert all(float(r.step_load.sum()) == 0 for r in routers(model)), "eval counted"
    assert all(float(r.active_counts.sum()) == 0 for r in routers(model))
    print("PASS eval-mode forward counts no load and no experts-per-token")

    model.train()
    with capture_routing(model) as routings:
        loss = lm_loss(model, input_ids)
    for layer, router in enumerate(routers(model)):
        index = routings[layer][0].expert_index
        filled = int((index >= 0).sum())
        assert float(router.step_load.sum()) == filled, (router.step_load, filled)
        hist = router.active_counts[:-1]
        assert int(hist.sum()) == input_ids.numel()
        k = torch.arange(1, router.max_experts + 1, device=hist.device)
        assert int((hist * k).sum()) == filled
    empty = int((routings[0][0].expert_index < 0).sum())
    print(
        f"PASS training forward: load counts {filled} filled slots ({empty} empty in "
        "layer 0), the histogram matches"
    )

    loss.backward()
    router = routers(model)[0]
    assert router.gate.weight.grad is not None
    assert float(router.gate.weight.grad.abs().sum()) > 0, "gate got no gradient"
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    ), "non-finite gradient"
    print("PASS gate gets a gradient, all gradients finite")

    load = router.step_load.clone()
    before = router.expert_bias.clone()
    model.after_optimizer_step()
    expected = before + router.bias_rate * torch.sign(load.mean() - load)
    torch.testing.assert_close(router.expert_bias, expected, rtol=0, atol=0)
    print(f"PASS bias update from filled-slot load {load.tolist()}")

    values = router.log_values()
    fractions = [float(values[f"active_k{k}"]) for k in range(1, 9)]
    assert abs(sum(fractions) - 1) < 1e-5, fractions
    assert float(router.active_counts.abs().sum()) == 0, "not reset"
    mass = float(values["selected_mass"])
    assert router.top_p - 1e-5 <= mass <= 1 + 1e-5 or fractions[-1] > 0, mass
    print(
        f"PASS log_values: experts-per-token fractions {[round(f, 3) for f in fractions]}"
        f", selected mass {mass:.3f}; reset after reading"
    )
    model.zero_grad(set_to_none=True)

    model.eval()
    with torch.no_grad():
        with capture_routing(model) as captured:
            plain = lm_loss(model, input_ids)
        first = {layer: records[0] for layer, records in captured.items()}
        with override_routing(model, first):
            replayed = lm_loss(model, input_ids)
    assert float(plain) == float(replayed), (float(plain), float(replayed))
    print(f"PASS capture/replay with empty slots reproduces the loss {float(plain):.6f}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    config = small_config()
    config.num_experts = 32
    config.num_experts_per_tok = 4
    config.router = "top_p"
    config.router_options = {"top_p": 0.3, "max_experts": 8, "bias_rate": 1e-2}
    model = LlamaCausalLM(config).to(device)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
            if name.endswith("router.gate.weight"):
                parameter.normal_(std=0.2)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)

    check_selection(routers(model)[0], device)
    check_training(model, input_ids)
    print("all checks passed")


if __name__ == "__main__":
    main()
