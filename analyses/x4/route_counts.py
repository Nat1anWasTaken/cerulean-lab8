"""
X4: per-token, per-layer number of experts a Stage 1 MoE checkpoint routes each token to, on a
fixed subset of the held-out LM-loss set.

    PYTHONPATH=<worktree of the run's commit> python route_counts.py \
        --checkpoint <step dir> --data heldout.npz --out out/<name>.npz [--routing expert_choice] \
        [--entropy]

- Model, packing and forward exactly as analyses/heldout/eval_heldout.py: load_checkpoint_model
  (eval mode, so each router runs its own inference path; C1 defaults to its causal predictor),
  TokenPacker(4096), src.trainer.forward_batch, bf16 autocast.
- Tokens: the first --rows packed rows of the held-out set (its documents are in the recipe's
  permutation order, so the front is an iid sample). Every arm sees exactly the same tokens.
- Count: (Routing.expert_index >= 0).sum(-1) per token and MoE layer, via capture_routing. Empty
  slots are -1 in every router here (A1 top-p, A2 null experts, C1 expert choice, D2 ReLU), and
  A2 marks a null-expert pick as -1 too, so the count is real experts only.
- Per token we also keep the model's own loss for the next token (NaN where there is no target),
  and with --entropy the entropy (nats) of its next-token distribution (the reference model, B1
  seed0).

Writes <out>.npz: counts [T, L] uint8, loss [T] float32, entropy [T] float32 (optional),
position_ids [T] int32 (position within the packed row's document piece), and
<out>.json with summary numbers.
"""

import argparse
import json
import time
from pathlib import Path

import numpy
import torch

from src.eval_checkpoint import load_checkpoint_model
from src.loss import IGNORE_INDEX
from src.moe import capture_routing
from src.recipe_loader import TokenPacker
from src.trainer import forward_batch

SEQ_LEN = 4096


def default_attn(device: torch.device) -> str:
    from src.attention import VARLEN_ATTENTION

    major, _ = torch.cuda.get_device_capability(device)
    return "flash_attention_3" if major == 9 else VARLEN_ATTENTION


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--routing", default=None, help="C1 only: predictor (default) or expert_choice")
    p.add_argument("--rows", type=int, default=2048, help="packed rows of 4096 to score")
    p.add_argument("--batch-rows", type=int, default=16)
    p.add_argument("--entropy", action="store_true")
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
    weight_c = model.get_output_embeddings().weight.to(torch.bfloat16)

    z = numpy.load(args.data)
    packer = TokenPacker(SEQ_LEN)
    packer.add(z["tokens"], z["lengths"])
    total_rows = min(args.rows, packer.rows_available())
    T = total_rows * SEQ_LEN

    counts = None
    loss_all = numpy.full(T, numpy.nan, dtype=numpy.float32)
    ent_all = numpy.full(T, numpy.nan, dtype=numpy.float32) if args.entropy else None
    pos_all = numpy.zeros(T, dtype=numpy.int32)
    slots = None

    row = 0
    while row < total_rows:
        rows = min(args.batch_rows, total_rows - row)
        batch = packer.take(rows)
        with capture_routing(model) as routings:
            hidden, labels = forward_batch(model, batch, device, varlen, pad_documents)
        layers = sorted(routings)
        if counts is None:
            counts = numpy.zeros((T, len(layers)), dtype=numpy.uint8)
            slots = int(routings[layers[0]][0].expert_index.shape[-1])
        n = rows * SEQ_LEN
        c = torch.stack(
            [(routings[layer][0].expert_index >= 0).sum(-1) for layer in layers], dim=-1
        )
        assert c.shape == (n, len(layers)), (c.shape, n)
        s = row * SEQ_LEN
        counts[s : s + n] = c.to(torch.uint8).cpu().numpy()
        pos_all[s : s + n] = batch["position_ids"].reshape(-1).numpy()

        hidden = hidden.reshape(-1, hidden.size(-1)).to(torch.bfloat16)
        labels2 = labels.reshape(rows, SEQ_LEN)
        shifted = torch.nn.functional.pad(labels2[:, 1:], (0, 1), value=IGNORE_INDEX).reshape(-1)
        loss = torch.full((n,), float("nan"), dtype=torch.float32, device=device)
        ent = torch.full((n,), float("nan"), dtype=torch.float32, device=device)
        for a in range(0, n, 8192):
            logits = (hidden[a : a + 8192] @ weight_c.T).float()
            lab = shifted[a : a + 8192]
            valid = lab != IGNORE_INDEX
            lse = torch.logsumexp(logits, dim=-1)
            tl = logits.gather(1, torch.where(valid, lab, 0)[:, None]).squeeze(1)
            loss[a : a + 8192] = torch.where(valid, lse - tl, float("nan"))
            if args.entropy:
                logp = logits - lse[:, None]
                ent[a : a + 8192] = -(logp.exp() * logp).sum(-1)
            del logits
        loss_all[s : s + n] = loss.cpu().numpy()
        if args.entropy:
            ent_all[s : s + n] = ent.cpu().numpy()
        row += rows

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"counts": counts, "loss": loss_all, "position_ids": pos_all}
    if args.entropy:
        arrays["entropy"] = ent_all
    numpy.savez(out.with_suffix(".npz"), **arrays)
    mean_per_layer = counts.mean(0)
    summary = {
        "name": args.name,
        "checkpoint": args.checkpoint,
        "routing": args.routing or "default",
        "attention": attn,
        "gpu": torch.cuda.get_device_name(device),
        "rows": total_rows,
        "tokens": T,
        "slots": slots,
        "mean_experts_per_token": float(mean_per_layer.mean()),
        "mean_experts_per_layer": [float(x) for x in mean_per_layer],
        "max_count": int(counts.max()),
        "loss_mean": float(numpy.nanmean(loss_all)),
        "seconds": time.time() - t0,
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
