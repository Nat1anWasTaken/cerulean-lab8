"""
Checks of the shared MoE machinery that a training run's metrics can't show. Run them
on a compute node (one GPU), e.g. on GB200 with an aarch64 uv first on PATH:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
        --cpus-per-task=16 --mem=64G --time=00:30:00 --output=logs/%x-%j.out \
        --job-name=check-moe --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen python -m src.check_moe'

    python -m src.check_moe [--checkpoint RUN_DIR/step-N]

1. LossFreeBiasRouter's bias update is bias += rate * sign(mean(load) - load), from the
   load of training forwards only (an eval-mode forward counts nothing), and the bias
   gets no gradient while the gate does.
2. capture_routing / override_routing: replaying a captured routing reproduces the
   loss, and forcing other experts changes it.
3. With --checkpoint: the checkpoint's expert_bias (resume.pt and
   moe_model.safetensors) is trained (nonzero), the same in both files, and loads back
   into a model built from its config.json.
4. With --snapshot (repeatable): a weights-only snapshot (weights-step-N, no
   resume.pt) loads with eval_checkpoint.load_checkpoint_model, and capture_routing
   records every layer's routing on it.

Each check prints PASS or raises.
"""

import argparse
import json
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812
from transformers.modeling_outputs import CausalLMOutputWithPast

from .checkpoint import MOE_WEIGHTS_FILE, load_unique_state_dict
from .model import LlamaCausalLM, ScalingLlamaConfig
from .moe import (
    LossFreeBiasRouter,
    Routing,
    capture_routing,
    moe_blocks,
    override_routing,
)
from .trainer import autocast


def small_config() -> ScalingLlamaConfig:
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
        router="lossfree_bias",
        router_options={"bias_rate": 1e-2},
    )


def lm_loss(model: LlamaCausalLM, input_ids: torch.Tensor) -> torch.Tensor:
    with autocast(input_ids.device):
        output = model.forward(
            input_ids=cast(torch.LongTensor, input_ids), return_logits=True
        )
    logits = cast(CausalLMOutputWithPast, output).logits
    assert logits is not None
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        input_ids[:, 1:].reshape(-1),
    )


def routers(model: LlamaCausalLM) -> list[LossFreeBiasRouter]:
    return [cast(LossFreeBiasRouter, block.router) for block in moe_blocks(model)]


def check_bias_update(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    router = routers(model)[0]
    num_tokens = input_ids.numel()
    k = router.num_experts_per_tok

    # Eval-mode forwards must not count load
    model.eval()
    with torch.no_grad():
        lm_loss(model, input_ids)
    assert all(float(r.step_load.sum()) == 0 for r in routers(model)), "eval counted"
    print("PASS eval-mode forward counts no load")

    # A training forward counts every token's k slots
    model.train()
    loss = lm_loss(model, input_ids)
    for r in routers(model):
        assert float(r.step_load.sum()) == num_tokens * k, float(r.step_load.sum())
    print(f"PASS training forward counts {num_tokens} tokens x k={k} slots per layer")

    # Gradients: the gate gets one (through the combine weights), the bias none
    loss.backward()
    assert router.gate.weight.grad is not None
    assert float(router.gate.weight.grad.abs().sum()) > 0, "gate got no gradient"
    assert not router.expert_bias.requires_grad
    print("PASS gate gets a gradient, expert_bias is a buffer without one")

    # The update rule, against the load just counted
    load = router.step_load.clone()
    before = router.expert_bias.clone()
    model.after_optimizer_step()
    expected = before + router.bias_rate * torch.sign(load.mean() - load)
    torch.testing.assert_close(router.expert_bias, expected, rtol=0, atol=0)
    assert float(router.step_load.abs().sum()) == 0, "step_load not reset"
    print(
        f"PASS bias update: load {load.tolist()} -> bias {router.expert_bias.tolist()}"
    )
    model.zero_grad(set_to_none=True)

    # The bias steers selection, not weights: a large bias on expert 0 makes every
    # token pick it, while the weights stay the renormalized unbiased scores
    router.expert_bias.zero_()
    router.expert_bias[0] = 100.0
    hidden = torch.randn(64, router.hidden_size, device=input_ids.device)
    model.eval()
    with torch.no_grad():
        routing = router(hidden, None)
    assert bool((routing.expert_index == 0).any(dim=-1).all()), "bias did not select"
    assert routing.scores is not None
    selected = routing.scores.gather(1, routing.expert_index)
    torch.testing.assert_close(
        routing.weight, selected / selected.sum(dim=-1, keepdim=True)
    )
    print("PASS bias picks experts; weights are the unbiased scores, renormalized")
    router.expert_bias.zero_()


def check_capture_override(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    model.eval()
    with torch.no_grad():
        plain = lm_loss(model, input_ids)
        with capture_routing(model) as routings:
            captured = lm_loss(model, input_ids)
        assert all(len(r) == 1 for r in routings.values())
        first = {layer: records[0] for layer, records in routings.items()}
        with override_routing(model, first):
            replayed = lm_loss(model, input_ids)

        # Force every token onto other experts: (index + 1) mod E, same weights
        num_experts = moe_blocks(model)[0].num_experts

        def shifted(layer: int, routing: Routing) -> Routing:
            return Routing((routing.expert_index + 1) % num_experts, routing.weight)

        with override_routing(model, shifted):
            forced = lm_loss(model, input_ids)

    record = first[0]
    assert record.logits is not None and record.scores is not None
    print(
        f"capture: layer 0 expert_index {tuple(record.expert_index.shape)}, "
        f"scores {tuple(record.scores.shape)}"
    )
    assert float(plain) == float(captured), (float(plain), float(captured))
    assert float(captured) == float(replayed), (float(captured), float(replayed))
    print(f"PASS capture leaves the loss and replay reproduces it: {float(plain):.6f}")
    assert abs(float(forced) - float(plain)) > 1e-4, "override had no effect"
    print(f"PASS forcing other experts changes the loss: {float(forced):.6f}")
    assert all(block.routing_hook is None for block in moe_blocks(model))
    print("PASS hooks are cleared after the context")


def check_checkpoint(path: Path, device: torch.device) -> None:
    from safetensors.torch import load_file

    resume = torch.load(path / "resume.pt", map_location="cpu")["model"]
    weights = load_file(str(path / MOE_WEIGHTS_FILE))
    keys = sorted(key for key in resume if key.endswith("router.expert_bias"))
    assert keys, "no expert_bias in resume.pt"
    for key in keys:
        bias = resume[key]
        assert float(bias.abs().max()) > 0, f"{key} is all zero: never updated"
        torch.testing.assert_close(weights[key], bias, rtol=0, atol=0)
    print(
        f"PASS {len(keys)} expert_bias buffers in resume.pt match {MOE_WEIGHTS_FILE}, "
        f"e.g. {keys[0]}: min {float(resume[keys[0]].min()):.4f}, "
        f"max {float(resume[keys[0]].max()):.4f}"
    )

    config = ScalingLlamaConfig.from_dict(
        json.loads((path / "config.json").read_text())
    )
    model = LlamaCausalLM(config).to(device)
    load_unique_state_dict(model, path / MOE_WEIGHTS_FILE, device)
    buffers = dict(model.named_buffers())
    for key in keys:
        torch.testing.assert_close(buffers[key].cpu(), resume[key], rtol=0, atol=0)
    print("PASS a model built from config.json loads the same biases")


def check_snapshot(path: Path, device: torch.device) -> None:
    from .eval_checkpoint import load_checkpoint_model

    assert not (path / "resume.pt").exists(), f"{path} is a full checkpoint"
    model = load_checkpoint_model(path, device)
    model.set_attn_implementation("sdpa")
    step = json.loads((path / "trainer_state.json").read_text())["step"]
    biases = [router.expert_bias for router in routers(model)]
    assert any(float(bias.abs().max()) > 0 for bias in biases), "bias never updated"
    vocab = model.config.vocab_size
    input_ids = torch.randint(0, vocab, (2, 256), device=device)
    with torch.no_grad(), capture_routing(model) as routings:
        loss = lm_loss(model, input_ids)
    layers = len(model.model.layers)
    assert len(routings) == layers and all(len(r) == 1 for r in routings.values())
    shape = tuple(routings[0][0].expert_index.shape)
    print(
        f"PASS snapshot {path.name} (step {step}) loads without resume.pt; "
        f"captured {layers} layers, expert_index {shape}, loss {float(loss):.3f}, "
        f"layer 0 bias std {float(biases[0].std()):.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="a MoE run's step-N directory")
    parser.add_argument(
        "--snapshot",
        type=Path,
        action="append",
        default=[],
        help="a MoE run's weights-step-N directory (repeatable)",
    )
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = LlamaCausalLM(small_config()).to(device)
    model.set_attn_implementation("sdpa")
    # Nonzero residual branches, so the experts' outputs reach the loss (the init
    # zeroes every down_proj)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)

    check_bias_update(model, input_ids)
    check_capture_override(model, input_ids)
    if arguments.checkpoint is not None:
        check_checkpoint(arguments.checkpoint, device)
    for snapshot in arguments.snapshot:
        check_snapshot(snapshot, device)
    print("all checks passed")


if __name__ == "__main__":
    main()
