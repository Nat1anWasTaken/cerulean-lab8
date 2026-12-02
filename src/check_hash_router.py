"""
Checks of F1's TokenHashRouter (--router token_hash) and of src/hash_table.py's
assignment, the sibling of src/check_moe.py. Run on a compute node (one GPU):

    python -m src.check_hash_router [--table F.pt] [--checkpoint RUN_DIR/step-N]

1. The assignment: on Zipf-distributed counts, every token id gets k distinct experts
   and the experts' loads are nearly equal (MaxVio small).
2. The router: experts = table[token id] for every token, whatever its context or
   position, in training and eval mode; weights are exactly 1/k; the router has no
   parameters; the block's load equals the bincount of table[ids].
3. With --table: the real table loads, [128256, k], k distinct experts per id.
4. With --checkpoint: resume.pt and moe_model.safetensors both hold every layer's
   table, equal to the router option's file, and a model built from config.json loads it.

Each check prints PASS or raises.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy
import torch

from .check_moe import lm_loss, small_config
from .checkpoint import MOE_WEIGHTS_FILE, load_unique_state_dict
from .hash_table import assign, expert_load, max_vio
from .model import LlamaCausalLM, ScalingLlamaConfig
from .moe import TokenHashRouter, moe_blocks


def check_assign() -> numpy.ndarray:
    rng = numpy.random.default_rng(0)
    vocab, experts, k = 1024, 8, 2
    counts = (1e6 / numpy.arange(1, vocab + 1) ** 1.1).astype(numpy.int64)
    counts = rng.permutation(counts)
    counts[rng.choice(vocab, 100, replace=False)] = 0  # some unseen ids
    table = assign(counts + 1.0, experts, k)
    assert table.shape == (vocab, k)
    assert all(len(set(row)) == k for row in table.tolist()), "repeated expert"
    vio = max_vio(expert_load(table, counts, experts))
    # The most frequent id is ~12% of the tokens, so of one expert's 25% share of the
    # slots; greedy can't split it, but fills the rest of the experts around it
    assert vio < 0.01, vio
    unseen = table[counts == 0]
    assert len({tuple(row) for row in unseen.tolist()}) > 1, "unseen ids all alike"
    print(f"PASS assign: Zipf counts, {experts} experts, k={k}: MaxVio {vio:.5f}")
    return table


def check_router(table: numpy.ndarray, device: torch.device) -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "table.pt"
        torch.save({"table": torch.from_numpy(table)}, path)
        config = small_config()
        config.router = "token_hash"
        config.router_options = {"table": str(path)}
        torch.manual_seed(0)
        model = LlamaCausalLM(config).to(device)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)

    blocks = moe_blocks(model)
    routers = [block.router for block in blocks]
    assert all(isinstance(r, TokenHashRouter) for r in routers)
    assert all(not list(r.parameters()) for r in routers), "router has parameters"
    print("PASS token_hash routers have no parameters")

    k = config.num_experts_per_tok
    expected_table = torch.from_numpy(table).long().to(device)
    input_ids = torch.randint(0, config.vocab_size, (4, 128), device=device)
    # The same ids in another order and other neighbors: same experts per id
    shuffled = input_ids.reshape(-1)[torch.randperm(input_ids.numel())].reshape(4, 128)

    from .moe import capture_routing

    for mode in ("train", "eval"):
        model.train(mode == "train")
        for ids in (input_ids, shuffled):
            with torch.no_grad(), capture_routing(model) as routings:
                lm_loss(model, ids)
            for layer, records in routings.items():
                routing = records[0]
                expected = expected_table[ids.reshape(-1)]
                assert torch.equal(routing.expert_index, expected), (mode, layer)
                assert bool((routing.weight == 1.0 / k).all()), "weights not 1/k"
                assert routing.weight.dtype == torch.float32
    print("PASS experts = table[id] in every layer, any context, train and eval; "
          f"weights exactly 1/{k}")

    # The block's training load counts exactly table[ids]'s slots
    for block in blocks:
        block.routing_counts.zero_()
    model.train()
    loss = lm_loss(model, input_ids)
    loss.backward()
    expected_load = torch.bincount(
        expected_table[input_ids.reshape(-1)].reshape(-1),
        minlength=config.num_experts,
    )
    for block in blocks:
        torch.testing.assert_close(
            block.routing_counts[: config.num_experts].long(), expected_load
        )
    expert = blocks[0].experts[0].gate_proj.weight  # type: ignore[union-attr]
    assert expert.grad is not None and float(expert.grad.abs().sum()) > 0
    print(f"PASS training load = bincount(table[ids]) {expected_load.tolist()}; "
          f"experts get gradients, loss {float(loss):.4f}")
    model.after_optimizer_step()  # nothing to update, must not fail


def check_table(path: Path) -> None:
    data = torch.load(path, map_location="cpu", weights_only=True)
    table = data["table"]
    assert table.shape == (128256, 4), table.shape
    assert bool((table.sort(dim=1).values.diff(dim=1) > 0).all()), "repeated expert"
    load = expert_load(table.numpy(), data["holdout_counts"].numpy(), 32)
    print(f"PASS table {path.name} {tuple(table.shape)}; holdout MaxVio "
          f"{max_vio(load):.5f}; meta {data['meta']}")


def check_checkpoint(path: Path, device: torch.device) -> None:
    from safetensors.torch import load_file

    config = json.loads((path / "config.json").read_text())
    reference = torch.load(
        config["router_options"]["table"], map_location="cpu", weights_only=True
    )["table"].to(torch.int32)
    resume = torch.load(path / "resume.pt", map_location="cpu")["model"]
    weights = load_file(str(path / MOE_WEIGHTS_FILE))
    keys = sorted(key for key in resume if key.endswith("router.table"))
    assert len(keys) == config["num_hidden_layers"], keys
    for key in keys:
        assert torch.equal(resume[key], reference), key
        assert torch.equal(weights[key], reference), key
    print(f"PASS {len(keys)} router tables in resume.pt and {MOE_WEIGHTS_FILE} "
          "equal the option's file")
    model = LlamaCausalLM(ScalingLlamaConfig.from_dict(config)).to(device)
    load_unique_state_dict(model, path / MOE_WEIGHTS_FILE, device)
    print("PASS a model built from config.json loads the checkpoint strictly")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    arguments = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    table = check_assign()
    check_router(table, device)
    if arguments.table is not None:
        check_table(arguments.table)
    if arguments.checkpoint is not None:
        check_checkpoint(arguments.checkpoint, device)
    print("all checks passed")


if __name__ == "__main__":
    main()
