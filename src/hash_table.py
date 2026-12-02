"""
Build F1's token-id hash table (TokenHashRouter, --router token_hash): every token id
gets a fixed set of k distinct experts, chosen so that each expert's expected load on
the training data is the same. Run it on a compute node (CPU only is enough):

    python -m src.hash_table --recipe s3://... --recipe-cache $WORK/recipe-cache \
        --tokens 500000000 --out $WORK/lab8-stage1/f1/hash-table-e32-k4.pt

1. Counts: reads the recipe exactly as train.py's data loader does (RecipeDataLoader,
   packed rows, as rank 0 of 1, so from the start of the recipe: the documents the
   first steps of training read), and counts every input token id until --tokens fit
   tokens, then --holdout-tokens more, counted separately to check the table on data
   it wasn't built from.
2. Assignment, greedy by frequency (longest processing time first): tokens in order
   of decreasing count c[t] (+1, so unseen ids also spread out instead of all landing
   on the same k experts); each takes the k experts with the lowest load so far, and
   adds c[t] to each of them. A token contributes c[t] to each of its k experts, so
   every expert's load is the number of slots it would get on the counted data.
3. Reports MaxVio = (max load - mean load) / mean load on the fit and holdout counts,
   the same quantity the training run logs as train/moe/max_vio (from real slots).

The output .pt holds {"table": int32 [vocab, k], "fit_counts", "holdout_counts":
int64 [vocab], "meta": {...}}; the router reads "table" only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy
import torch

from .recipe.cache import localize_recipe
from .recipe.recipe import load_recipe
from .recipe_loader import RecipeDataLoader

VOCAB_SIZE = 128256  # train.py's VOCAB_SIZE (Llama 3 tokenizer)


def count_tokens(
    recipe_uri: str,
    recipe_cache: Path | None,
    budgets: list[int],
    seq_len: int,
    workers: int,
) -> list[numpy.ndarray]:
    """One [vocab] count per budget, over consecutive spans of the recipe's packed
    input tokens"""
    recipe = load_recipe(recipe_uri)
    if recipe_cache is not None:
        recipe = localize_recipe(recipe, recipe_cache)
    print(f"recipe {recipe_uri}: {recipe.total_tokens:,} tokens, phases "
          f"{[(p.name, p.tokens) for p in recipe.phases]}", flush=True)
    loader = RecipeDataLoader(recipe, seq_len, micro_batch_size=64, workers=workers)

    counts = [numpy.zeros(VOCAB_SIZE, numpy.int64) for _ in budgets]
    span, seen, start = 0, 0, time.time()
    for batch in loader:
        ids = batch["input_ids"].reshape(-1).numpy()
        counts[span] += numpy.bincount(ids, minlength=VOCAB_SIZE)
        seen += ids.size
        if seen % (50 * 2**20) < ids.size:
            print(f"  span {span}: {seen:,} tokens, "
                  f"{seen / (time.time() - start) / 1e6:.2f}M tokens/s", flush=True)
        if seen >= budgets[span]:
            span, seen = span + 1, 0
            if span == len(budgets):
                break
    return counts


def assign(weights: numpy.ndarray, num_experts: int, k: int) -> numpy.ndarray:
    """Greedy balanced assignment: [vocab] weights -> [vocab, k] distinct experts"""
    table = numpy.empty((weights.size, k), numpy.int32)
    load = numpy.zeros(num_experts, numpy.float64)
    # Stable, so ties (e.g. every unseen id) keep id order and the table is reproducible
    for token in numpy.argsort(-weights, kind="stable"):
        # The k least loaded experts; a stable sort breaks load ties by expert index
        experts = numpy.argsort(load, kind="stable")[:k]
        table[token] = experts
        load[experts] += weights[token]
    return table


def expert_load(table: numpy.ndarray, counts: numpy.ndarray, num_experts: int):
    return numpy.bincount(
        table.reshape(-1),
        weights=numpy.repeat(counts, table.shape[1]).astype(numpy.float64),
        minlength=num_experts,
    )


def max_vio(load: numpy.ndarray) -> float:
    return float((load.max() - load.mean()) / load.mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--recipe-cache", type=Path)
    parser.add_argument("--tokens", type=int, default=500_000_000)
    parser.add_argument("--holdout-tokens", type=int, default=100_000_000)
    parser.add_argument("--num-experts", type=int, default=32)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()

    fit, holdout = count_tokens(
        arguments.recipe,
        arguments.recipe_cache,
        [arguments.tokens, arguments.holdout_tokens],
        arguments.seq_len,
        arguments.workers,
    )
    table = assign(fit.astype(numpy.float64) + 1.0, arguments.num_experts, arguments.k)

    assert all(len(set(row)) == arguments.k for row in table[:1000].tolist())
    fit_load = expert_load(table, fit, arguments.num_experts)
    holdout_load = expert_load(table, holdout, arguments.num_experts)
    top = numpy.argsort(-fit)[:5]
    meta = {
        "recipe": arguments.recipe,
        "fit_tokens": int(fit.sum()),
        "holdout_tokens": int(holdout.sum()),
        "num_experts": arguments.num_experts,
        "k": arguments.k,
        "seen_ids": int((fit > 0).sum()),
        "top_ids": [[int(t), float(fit[t] / fit.sum())] for t in top],
        "fit_max_vio": max_vio(fit_load),
        "holdout_max_vio": max_vio(holdout_load),
        "fit_min_vio": float((fit_load.min() - fit_load.mean()) / fit_load.mean()),
        "holdout_min_vio": float(
            (holdout_load.min() - holdout_load.mean()) / holdout_load.mean()
        ),
        "rule": "greedy LPT over count+1, k least-loaded experts per token",
    }
    print(json.dumps(meta, indent=2))
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "table": torch.from_numpy(table),
            "fit_counts": torch.from_numpy(fit),
            "holdout_counts": torch.from_numpy(holdout),
            "meta": meta,
        },
        arguments.out,
    )
    arguments.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {arguments.out}")


if __name__ == "__main__":
    main()
