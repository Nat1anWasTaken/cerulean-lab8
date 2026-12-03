"""
X5: per-expert routed load of a Stage 1 MoE checkpoint on a fixed subset of the held-out set,
for MaxVio (load balance) against held-out loss.

    PYTHONPATH=<worktree of the run's commit> python route_load.py \
        --checkpoint <step dir> --data heldout.npz --out out/<name>.npz [--routing expert_choice]

- Model, packing and forward exactly as analyses/heldout/eval_heldout.py and X4's route_counts.py:
  load_checkpoint_model (eval mode, so each router runs its own inference path; C1 defaults to its
  causal predictor), TokenPacker(4096), src.trainer.forward_batch.
- Tokens: the first --rows packed rows of the held-out set (default 2048 rows = 8.39M tokens, the
  same tokens as X4). Every checkpoint sees exactly the same tokens.
- Load: for each forward of --batch-rows rows and each MoE layer, the number of filled slots that
  went to each real expert, bincount(Routing.expert_index[expert_index >= 0], minlength=E), via
  capture_routing. Empty slots (A1 top-p, D2 ReLU, C1 expert choice) and A2's null-expert picks are
  -1 and are not counted, so the load is real-expert load only.

Writes <out>.npz: load [B, L, E] int64 (B forwards), tokens [B] int64; and <out>.json with
MaxVio summaries (analyze.py recomputes everything from the npz).
"""

import argparse
import json
import time
from pathlib import Path

import numpy
import torch

from src.eval_checkpoint import load_checkpoint_model
from src.moe import capture_routing, moe_blocks
from src.recipe_loader import TokenPacker
from src.trainer import forward_batch

SEQ_LEN = 4096


def default_attn(device: torch.device) -> str:
    from src.attention import VARLEN_ATTENTION

    major, _ = torch.cuda.get_device_capability(device)
    return "flash_attention_3" if major == 9 else VARLEN_ATTENTION


def max_vio(load: numpy.ndarray) -> numpy.ndarray:
    """load [..., E] -> (max load - mean load) / mean load over the last axis"""
    mean = load.mean(-1)
    return (load.max(-1) - mean) / numpy.maximum(mean, 1e-12)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--routing", default=None, help="C1 only: predictor (default) or expert_choice")
    p.add_argument("--rows", type=int, default=2048, help="packed rows of 4096 to route")
    p.add_argument("--batch-rows", type=int, default=16)
    args = p.parse_args()
    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    model = load_checkpoint_model(Path(args.checkpoint), device)
    attn = default_attn(device)
    model.set_attn_implementation(attn)
    if args.routing:
        from src.moe import set_eval_routing

        set_eval_routing(model, args.routing)
    from src.attention import uses_varlen_attention

    varlen = uses_varlen_attention(model.config)
    assert varlen, attn
    pad_documents = attn == "varlen"
    assert not pad_documents or args.routing is None, "expert_choice eval needs unpadded rows"
    blocks = list(moe_blocks(model))
    E = int(blocks[0].num_experts)
    assert all(int(b.num_experts) == E for b in blocks)

    z = numpy.load(args.data)
    packer = TokenPacker(SEQ_LEN)
    packer.add(z["tokens"], z["lengths"])
    total_rows = min(args.rows, packer.rows_available())

    loads, tokens = [], []
    slots = None
    row = 0
    while row < total_rows:
        rows = min(args.batch_rows, total_rows - row)
        batch = packer.take(rows)
        with capture_routing(model) as routings:
            forward_batch(model, batch, device, varlen, pad_documents)
        layers = sorted(routings)
        per_layer = []
        for layer in layers:
            assert len(routings[layer]) == 1, (layer, len(routings[layer]))
            ei = routings[layer][0].expert_index
            slots = int(ei.shape[-1])
            assert ei.shape[0] == rows * SEQ_LEN, (ei.shape, rows)
            assert int(ei.max()) < E
            per_layer.append(torch.bincount(ei[ei >= 0].reshape(-1), minlength=E))
        loads.append(torch.stack(per_layer).cpu().numpy().astype(numpy.int64))
        tokens.append(rows * SEQ_LEN)
        row += rows

    load = numpy.stack(loads)  # [B, L, E]
    tok = numpy.asarray(tokens, dtype=numpy.int64)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    numpy.savez(out.with_suffix(".npz"), load=load, tokens=tok)
    glob = max_vio(load.sum(0))  # [L]
    summary = {
        "name": args.name,
        "checkpoint": args.checkpoint,
        "routing": args.routing or "default",
        "attention": attn,
        "gpu": torch.cuda.get_device_name(device),
        "rows": total_rows,
        "tokens": int(tok.sum()),
        "num_experts": E,
        "num_layers": int(load.shape[1]),
        "slots": slots,
        "experts_per_token": float(load.sum() / tok.sum() / load.shape[1]),
        "max_vio_global_per_layer": [float(x) for x in glob],
        "max_vio_global_mean": float(glob.mean()),
        "max_vio_global_worst": float(glob.max()),
        "seconds": time.time() - t0,
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "max_vio_global_per_layer"}), flush=True)


if __name__ == "__main__":
    main()
