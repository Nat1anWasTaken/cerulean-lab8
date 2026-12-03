"""
R2 layer-0 collapse check: route the same held-out tokens through R2 checkpoints in eval mode
and in train mode, and describe each layer's routing.

    PYTHONPATH=<worktree at 83fb39f> python route_check.py --data heldout.npz \
        --out out.json <checkpoint dir> [<checkpoint dir> ...]

- Model and forward as X5's route_load.py: load_checkpoint_model (fp32 weights, eval mode),
  TokenPacker(4096) on the first --rows rows of the held-out set, src.trainer.forward_batch (bf16
  autocast), capture_routing.
- Train mode: the same batch again after model.train(), with gradients enabled as in training,
  but no backward, no optimizer step and no after_optimizer_step, so the bias never moves. The
  two expert_index tensors are compared slot by slot and as sets.
- Per layer: load per expert, MaxVio, experts used, the bias spread (max - min) against the
  softmax scores' range [0, 1], the share of tokens whose 4 experts are exactly the top 4 of the
  bias alone, and the counterfactual routing without the bias, topk(scores), with its MaxVio.
- Layer 0 in detail: per-expert bias, mean norm, mean score, top-1-by-norm share and load.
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


def max_vio(load: torch.Tensor) -> float:
    load = load.double()
    mean = load.mean()
    return float((load.max() - mean) / mean) if mean > 0 else 0.0


def layer_stats(routing, bias: torch.Tensor, k: int, detail: bool) -> dict:
    index = routing.expert_index  # [N, k]
    scores = routing.scores.float()  # [N, E] softmax of the norms
    norms = routing.logits.float()  # [N, E]
    E = scores.shape[1]
    load = torch.bincount(index.reshape(-1), minlength=E)
    bias_top = set(bias.topk(k).indices.tolist())
    chosen_sets = index.sort(dim=-1).values
    bias_top_t = torch.tensor(sorted(bias_top), device=index.device)
    all_bias_top = (chosen_sets == bias_top_t).all(-1).float().mean().item()
    nobias = scores.topk(k, dim=-1).indices
    nobias_load = torch.bincount(nobias.reshape(-1), minlength=E)
    same_as_nobias = (nobias.sort(-1).values == chosen_sets).all(-1).float().mean().item()
    top1 = norms.argmax(-1)
    srt = scores.sort(dim=-1, descending=True).values
    out = {
        "max_vio": max_vio(load),
        "experts_used": int((load > 0).sum()),
        "load": load.tolist(),
        "bias_spread": float(bias.max() - bias.min()),
        "bias_std": float(bias.std()),
        "bias_mean": float(bias.mean()),
        "score_top1_mean": float(srt[:, 0].mean()),
        "score_top4_sum_mean": float(srt[:, :k].sum(-1).mean()),
        "score_gap_k_k1_mean": float((srt[:, k - 1] - srt[:, k]).mean()),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_max": float(norms.max()),
        "frac_tokens_routed_to_bias_top4": all_bias_top,
        "frac_tokens_same_as_unbiased_topk": same_as_nobias,
        "unbiased_max_vio": max_vio(nobias_load),
        "unbiased_experts_used": int((nobias_load > 0).sum()),
        "top1_norm_distinct_experts": int(torch.unique(top1).numel()),
    }
    if detail:
        out["per_expert"] = {
            "bias": bias.tolist(),
            "norm_mean": norms.mean(0).tolist(),
            "score_mean": scores.mean(0).tolist(),
            "top1_norm_share": (torch.bincount(top1, minlength=E).float() / top1.numel()).tolist(),
            "unbiased_load": nobias_load.tolist(),
        }
    return out


def route(model, batch, device, train: bool) -> dict:
    model.train(train)
    with torch.set_grad_enabled(train), capture_routing(model) as routings:
        out, _ = forward_batch(model, batch, device, True, False)
        del out
    model.eval()
    return {layer: r[0] for layer, r in routings.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--no-train-mode", action="store_true")
    p.add_argument(
        "--attn",
        default="flash_attention_3",
        help="attention implementation; training on GB200 used src.attention's varlen one",
    )
    args = p.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    z = numpy.load(args.data)
    results = []
    for ckpt in args.checkpoints:
        t0 = time.time()
        packer = TokenPacker(SEQ_LEN)
        packer.add(z["tokens"], z["lengths"])
        batch = packer.take(args.rows)
        model = load_checkpoint_model(Path(ckpt), device)
        model.set_attn_implementation(args.attn)
        blocks = {b.layer_idx: b for b in moe_blocks(model)}
        k = int(model.config.num_experts_per_tok)
        biases_before = {i: b.router.expert_bias.clone() for i, b in blocks.items()}
        ev = route(model, batch, device, train=False)
        res = {"checkpoint": ckpt, "tokens": args.rows * SEQ_LEN, "layers": {}}
        for layer in sorted(ev):
            res["layers"][layer] = {
                "eval": layer_stats(ev[layer], biases_before[layer], k, detail=layer == 0)
            }
        if not args.no_train_mode:
            tr = route(model, batch, device, train=True)
            for layer in sorted(tr):
                a, b = ev[layer].expert_index, tr[layer].expert_index
                res["layers"][layer]["train_vs_eval"] = {
                    "slot_match": float((a == b).float().mean()),
                    "set_match": float((a.sort(-1).values == b.sort(-1).values).all(-1).float().mean()),
                    "train_max_vio": max_vio(torch.bincount(b.reshape(-1), minlength=int(blocks[layer].num_experts))),
                    "norm_max_abs_diff": float((ev[layer].logits - tr[layer].logits).abs().max()),
                }
            for i, b in blocks.items():
                assert torch.equal(b.router.expert_bias, biases_before[i]), "bias moved"
        res["seconds"] = time.time() - t0
        l0 = res["layers"][0]["eval"]
        print(
            f"{ckpt}: L0 max_vio {l0['max_vio']:.3f} used {l0['experts_used']} bias_spread "
            f"{l0['bias_spread']:.3f} to_bias_top4 {l0['frac_tokens_routed_to_bias_top4']:.3f} "
            f"unbiased_max_vio {l0['unbiased_max_vio']:.3f}"
            + (f" train/eval set_match {res['layers'][0]['train_vs_eval']['set_match']:.4f}" if not args.no_train_mode else ""),
            flush=True,
        )
        results.append(res)
        del model
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
