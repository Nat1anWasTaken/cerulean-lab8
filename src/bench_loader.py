"""
Throughput of the training data pipeline alone, without a model: how many tokens per
second each rank's loader can hand to the trainer.

    python -m src.bench_loader --recipe s3://mix-and-match/recipes/dolma-v1_7-30b-v3 \\
        --recipe-cache /work/u9216411/acd115198/recipe-cache \\
        --world-size 64 --local-ranks 8 --seconds 120 \\
        --run-name debug-bench-loader-cache-w64

It benchmarks RecipeDataLoader with --loader-workers worker processes per rank.

Starts --local-ranks processes, ranks 0 .. local_ranks - 1 of a --world-size run, the
load one node of that run puts on its CPUs, page cache and storage. Each pulls batches
exactly as Trainer does (next() on the loader) and reports the tokens it got per
second after --warmup-seconds. Run it on a compute node with the CPUs a training job
would have (scripts/bench-loader.sbatch), since the loader shares them with nothing
else here and would look faster than in training if given more.
"""

import argparse
import multiprocessing
import os
import time
from collections.abc import Iterable
from pathlib import Path

from .data import Batch
from .loggers import WandbLogger
from .recipe import cache
from .recipe.recipe import load_recipe
from .recipe_loader import RecipeDataLoader

WANDB_PROJECT = "lab7-data-curation"


def build_loader(arguments: argparse.Namespace, rank: int) -> Iterable[Batch]:
    recipe = load_recipe(arguments.recipe)

    if arguments.recipe_cache is not None:
        recipe = cache.localize_recipe(recipe, arguments.recipe_cache)

    return RecipeDataLoader(
        recipe,
        arguments.seq_len,
        arguments.micro_batch_size,
        rank=rank,
        world_size=arguments.world_size,
        workers=arguments.loader_workers,
    )


def run_rank(
    arguments: argparse.Namespace,
    rank: int,
    cpus: list[int] | None,
    results: multiprocessing.Queue[tuple[int, float, float, int]],
) -> None:
    if cpus is not None:
        os.sched_setaffinity(0, cpus)

    loader = build_loader(arguments, rank)
    start = time.perf_counter()
    iterator = iter(loader)
    first_batch_seconds = 0.0
    measure_start: float | None = None
    tokens = 0

    for index, batch in enumerate(iterator):
        now = time.perf_counter()

        if index == 0:
            first_batch_seconds = now - start

        if measure_start is None:
            if now - start >= arguments.warmup_seconds:
                measure_start = now
            continue

        tokens += batch["input_ids"].numel()

        if now - measure_start >= arguments.seconds:
            break

    assert measure_start is not None, "the recipe ran out during warmup"
    seconds = time.perf_counter() - measure_start
    results.put((rank, tokens / seconds, first_batch_seconds, tokens))


def split_cpus(local_ranks: int) -> list[list[int] | None]:
    """
    This job's CPUs split into local_ranks equal, contiguous groups, one per process,
    like torchrun ranks sharing a node. None when there are fewer CPUs than processes
    """
    cpus = sorted(os.sched_getaffinity(0))
    per_rank = len(cpus) // local_ranks

    if per_rank == 0:
        return [None] * local_ranks

    return [cpus[i * per_rank : (i + 1) * per_rank] for i in range(local_ranks)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--recipe-cache", type=Path)
    parser.add_argument("--loader-workers", type=int, default=4)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--local-ranks", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--warmup-seconds", type=float, default=30)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--run-name", required=True, help="the wandb run")
    parser.add_argument("--no-wandb", action="store_true", help="log to console only")
    arguments = parser.parse_args()

    if arguments.local_ranks > arguments.world_size:
        parser.error("--local-ranks can't exceed --world-size")

    context = multiprocessing.get_context("spawn")
    results: multiprocessing.Queue[tuple[int, float, float, int]] = context.Queue()
    processes = [
        context.Process(target=run_rank, args=(arguments, rank, cpus, results))
        for rank, cpus in zip(
            range(arguments.local_ranks), split_cpus(arguments.local_ranks), strict=True
        )
    ]

    for process in processes:
        process.start()

    rows = sorted(results.get() for _ in processes)

    for process in processes:
        process.join()

    for rank, tokens_per_second, first_batch_seconds, tokens in rows:
        print(
            f"rank {rank}: {tokens_per_second:,.0f} tokens/s "
            f"({tokens:,} tokens, first batch after {first_batch_seconds:.1f} s)",
            flush=True,
        )

    slowest = min(row[1] for row in rows)
    total = sum(row[1] for row in rows)
    print(
        f"slowest rank {slowest:,.0f} tokens/s, node total {total:,.0f} tokens/s",
        flush=True,
    )

    if not arguments.no_wandb:
        logger = WandbLogger(WANDB_PROJECT, arguments.run_name, vars(arguments))
        logger.log(
            {
                "bench/slowest_rank_tokens_per_second": slowest,
                "bench/node_tokens_per_second": total,
                **{
                    f"bench/rank{rank}/tokens_per_second": tokens_per_second
                    for rank, tokens_per_second, _, _ in rows
                },
                **{
                    f"bench/rank{rank}/first_batch_seconds": first_batch_seconds
                    for rank, _, first_batch_seconds, _ in rows
                },
            },
            step=0,
        )
        logger.finish()


if __name__ == "__main__":
    main()
