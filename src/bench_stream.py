"""
Measurements that decide how to stream a recipe straight from its Lance sources:

  1. which Lance dataset and version each shard store was prepared from
  2. single-core tokenizer throughput, and tokens per character, per source
  3. random-access reads: Lance take of documents drawn uniformly from a dataset
  4. sequential reads: contiguous row ranges at random places in a dataset
  5. random-access reads from a local copy of a few fragments (src/mirror.py), made by
     one job with --mirror-fetch and read by another, so the page cache is cold

    python -m src.bench_stream --store-template \\
        's3://mix-and-match/sources/dolma-v1_7-{source}-llama3' --take-source cc_en_head \\
        --run-name debug-bench-stream-dolma

Run it on a compute node (scripts/bench-stream.sbatch). Read-only.
"""

import argparse
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

import numpy

from .loggers import ConsoleLogger, WandbLogger
from .mirror import fetch_fragments, read_mirror
from .recipe.compilers.dolma_v1_7 import PLACEHOLDER, WEIGHTS
from .tokenizer import ShardStore, load_tokenizer, open_dataset

TOKENIZER_NAME = "meta-llama/Llama-3.2-1B"
WANDB_PROJECT = "lab7-data-curation"


def dataset_of(store_uri: str) -> tuple[str, int]:
    metadata = ShardStore(store_uri).read_json("metadata.json")
    assert metadata is not None, f"no metadata.json in {store_uri}"
    return str(metadata["dataset"]), int(metadata["dataset_version"])  # type: ignore[arg-type]


def sample_texts(
    dataset_uri: str, version: int, characters: int, seed: int
) -> list[str]:
    """
    Texts from a few random fragments, about characters characters in all
    """
    dataset = open_dataset(dataset_uri, version)
    fragments = dataset.get_fragments()
    random_generator = numpy.random.default_rng(seed)
    texts: list[str] = []
    total = 0

    for index in random_generator.permutation(len(fragments))[:4]:
        fragment = fragments[int(index)]
        rows = fragment.count_rows()
        offset = int(random_generator.integers(max(rows - 4096, 1)))

        for batch in fragment.to_batches(
            columns=["text"], offset=offset, limit=4096, batch_size=1024
        ):
            for text in batch.column("text").to_pylist():
                if text:
                    texts.append(text)
                    total += len(text)

            if total >= characters:
                return texts

    return texts


def measure_tokenizer(texts: list[str], tokenizer) -> tuple[float, float, float]:  # noqa: ANN001
    """
    (characters per second, tokens per second, tokens per character) on this thread,
    encoding in batches of 256 texts as a loader worker would
    """
    characters = sum(len(text) for text in texts)
    start = time.perf_counter()
    tokens = 0

    for index in range(0, len(texts), 256):
        encoded = tokenizer(
            texts[index : index + 256],
            add_special_tokens=False,
            return_attention_mask=False,
        )
        tokens += sum(len(ids) + 2 for ids in encoded["input_ids"])

    seconds = time.perf_counter() - start
    return characters / seconds, tokens / seconds, tokens / characters


def measure_take(
    dataset_uri: str, version: int, batch: int, concurrency: int, seconds: float
) -> tuple[float, float]:
    """
    (documents per second, text MB per second) of take() of batch documents drawn
    uniformly from the whole dataset, concurrency calls in flight
    """
    dataset = open_dataset(dataset_uri, version)
    rows = dataset.count_rows()
    random_generator = numpy.random.default_rng(0)

    def one(_: int) -> tuple[int, int]:
        indices = numpy.sort(
            numpy.random.default_rng(random_generator.integers(2**63)).choice(
                rows, size=batch, replace=False
            )
        )
        table = dataset.take(indices.tolist(), columns=["text"])
        texts = table.column("text").to_pylist()
        return len(texts), sum(len(text.encode()) for text in texts if text)

    documents = 0
    text_bytes = 0
    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        submitted = [pool.submit(one, i) for i in range(concurrency)]
        index = concurrency

        while submitted:
            future = submitted.pop(0)
            got_documents, got_bytes = future.result()
            documents += got_documents
            text_bytes += got_bytes

            if time.perf_counter() - start < seconds:
                submitted.append(pool.submit(one, index))
                index += 1

    elapsed = time.perf_counter() - start
    return documents / elapsed, text_bytes / 1e6 / elapsed


def run_concurrently(
    one: Callable[[numpy.random.Generator], tuple[int, int]],
    concurrency: int,
    seconds: float,
) -> tuple[float, float]:
    """
    Calls one with its own random generator, concurrency calls in flight, for seconds.
    Returns (documents per second, text MB per second) from what the calls return
    """
    documents = 0
    text_bytes = 0
    start = time.perf_counter()
    index = 0

    def submit(pool: ThreadPoolExecutor) -> Future[tuple[int, int]]:
        nonlocal index
        index += 1
        return pool.submit(one, numpy.random.default_rng([1, index]))

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        submitted = [submit(pool) for _ in range(concurrency)]

        while submitted:
            got_documents, got_bytes = submitted.pop(0).result()
            documents += got_documents
            text_bytes += got_bytes

            if time.perf_counter() - start < seconds:
                submitted.append(submit(pool))

    elapsed = time.perf_counter() - start
    return documents / elapsed, text_bytes / 1e6 / elapsed


def text_size(texts: list[str | None]) -> tuple[int, int]:
    return len(texts), sum(len(text.encode()) for text in texts if text)


def measure_scan(
    dataset_uri: str, version: int, rows: int, concurrency: int, seconds: float
) -> tuple[float, float]:
    """
    Reads of rows consecutive rows at a random offset of a random fragment
    """
    dataset = open_dataset(dataset_uri, version)
    fragments = dataset.get_fragments()
    counts = [fragment.count_rows() for fragment in fragments]

    def one(random_generator: numpy.random.Generator) -> tuple[int, int]:
        index = int(random_generator.integers(len(fragments)))
        offset = int(random_generator.integers(max(counts[index] - rows, 1)))
        table = fragments[index].to_table(columns=["text"], offset=offset, limit=rows)
        return text_size(table.column("text").to_pylist())

    return run_concurrently(one, concurrency, seconds)


def measure_fragment_take(
    dataset_uri: str,
    version: int,
    fragment_ids: list[int],
    batch: int,
    concurrency: int,
    seconds: float,
) -> tuple[float, float]:
    """
    Takes of batch documents drawn uniformly from the given fragments, one take per
    fragment, the way a loader with a local copy would read
    """
    dataset = open_dataset(dataset_uri, version)
    fragments = [dataset.get_fragment(fragment_id) for fragment_id in fragment_ids]
    counts = numpy.array([fragment.count_rows() for fragment in fragments])
    bounds = numpy.concatenate([[0], numpy.cumsum(counts)])

    def one(random_generator: numpy.random.Generator) -> tuple[int, int]:
        rows = numpy.sort(
            random_generator.choice(bounds[-1], size=batch, replace=False)
        )
        which = numpy.searchsorted(bounds, rows, side="right") - 1
        documents = 0
        text_bytes = 0

        for index in numpy.unique(which):
            offsets = (rows[which == index] - bounds[index]).tolist()
            table = fragments[int(index)].take(offsets, columns=["text"])
            got_documents, got_bytes = text_size(table.column("text").to_pylist())
            documents += got_documents
            text_bytes += got_bytes

        return documents, text_bytes

    return run_concurrently(one, concurrency, seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store-template", required=True)
    parser.add_argument("--take-source", action="append", default=[])
    parser.add_argument("--tokenize-characters", type=int, default=20_000_000)
    parser.add_argument("--take-seconds", type=float, default=30)
    parser.add_argument("--skip-tokenize", action="store_true")
    parser.add_argument("--scan-source", action="append", default=[])
    parser.add_argument("--mirror", help="local copy for --mirror-fetch / --local-take")
    parser.add_argument("--mirror-source", default="cc_en_head")
    parser.add_argument("--mirror-fragments", type=int, default=4)
    parser.add_argument("--mirror-fetch", action="store_true")
    parser.add_argument("--local-take", action="store_true")
    parser.add_argument("--run-name", required=True, help="the wandb run")
    parser.add_argument("--no-wandb", action="store_true", help="log to console only")
    arguments = parser.parse_args()

    logger: ConsoleLogger | WandbLogger = (
        ConsoleLogger()
        if arguments.no_wandb
        else WandbLogger(WANDB_PROJECT, arguments.run_name, vars(arguments))
    )
    # Every measurement is logged once, so each gets its own step
    step = 0

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    datasets = {}

    with ThreadPoolExecutor(max_workers=19) as pool:
        stores = {
            name: arguments.store_template.replace(PLACEHOLDER, name)
            for name in WEIGHTS
        }
        for name, found in zip(stores, pool.map(dataset_of, stores.values())):
            datasets[name] = found
            print(f"dataset {name}: {found[0]} @ version {found[1]}", flush=True)

    print("datasets " + json.dumps(datasets), flush=True)

    if not arguments.skip_tokenize:
        tokenizer = load_tokenizer(TOKENIZER_NAME)

        for name, (uri, version) in datasets.items():
            texts = sample_texts(uri, version, arguments.tokenize_characters, seed=0)
            chars_per_second, tokens_per_second, tokens_per_char = measure_tokenizer(
                texts, tokenizer
            )
            print(
                f"tokenize {name}: {len(texts)} docs, "
                f"{chars_per_second / 1e6:.2f} M chars/s, "
                f"{tokens_per_second / 1e3:.0f} k tokens/s on one core, "
                f"{tokens_per_char:.4f} tokens/char",
                flush=True,
            )
            logger.log(
                {
                    f"tokenize/{name}/chars_per_second": chars_per_second,
                    f"tokenize/{name}/tokens_per_second": tokens_per_second,
                    f"tokenize/{name}/tokens_per_char": tokens_per_char,
                },
                step=step,
            )
            step += 1

    for name in arguments.take_source:
        uri, version = datasets[name]

        for batch, concurrency in [(64, 4), (256, 4), (256, 16), (1024, 16), (256, 64)]:
            docs_per_second, mb_per_second = measure_take(
                uri, version, batch, concurrency, arguments.take_seconds
            )
            print(
                f"take {name}: batch {batch} x {concurrency} in flight: "
                f"{docs_per_second:,.0f} docs/s, {mb_per_second:.1f} MB/s of text",
                flush=True,
            )
            key = f"take/{name}/batch{batch}x{concurrency}"
            logger.log(
                {
                    f"{key}/docs_per_second": docs_per_second,
                    f"{key}/text_mb_per_second": mb_per_second,
                },
                step=step,
            )
            step += 1

    for name in arguments.scan_source:
        uri, version = datasets[name]

        for rows, concurrency in [(1024, 4), (1024, 16), (8192, 4), (8192, 16)]:
            docs_per_second, mb_per_second = measure_scan(
                uri, version, rows, concurrency, arguments.take_seconds
            )
            print(
                f"scan {name}: {rows} rows x {concurrency} in flight: "
                f"{docs_per_second:,.0f} docs/s, {mb_per_second:.1f} MB/s of text",
                flush=True,
            )
            key = f"scan/{name}/rows{rows}x{concurrency}"
            logger.log(
                {
                    f"{key}/docs_per_second": docs_per_second,
                    f"{key}/text_mb_per_second": mb_per_second,
                },
                step=step,
            )
            step += 1

    if arguments.mirror_fetch or arguments.local_take:
        if arguments.mirror is None:
            parser.error("--mirror-fetch and --local-take need --mirror")

        uri, version = datasets[arguments.mirror_source]

    if arguments.mirror_fetch:
        fragment_ids = sorted(
            fragment.fragment_id
            for fragment in open_dataset(uri, version).get_fragments()
        )[: arguments.mirror_fragments]
        start = time.perf_counter()
        fetch_fragments(uri, version, arguments.mirror, fragment_ids, workers=32)
        print(
            f"mirror: fragments {fragment_ids} of {uri} in "
            f"{time.perf_counter() - start:.0f} s",
            flush=True,
        )

    if arguments.local_take:
        info = read_mirror(arguments.mirror)
        assert info is not None, f"no mirror in {arguments.mirror}"
        fragment_ids = sorted(info.fragment_ids)

        for label, dataset_uri in [("local", arguments.mirror), ("s3", uri)]:
            for batch, concurrency in [(64, 4), (256, 4), (256, 16), (1024, 16)]:
                docs_per_second, mb_per_second = measure_fragment_take(
                    dataset_uri,
                    version,
                    fragment_ids,
                    batch,
                    concurrency,
                    arguments.take_seconds,
                )
                print(
                    f"fragment take {label} {arguments.mirror_source}: batch {batch} "
                    f"x {concurrency} in flight: {docs_per_second:,.0f} docs/s, "
                    f"{mb_per_second:.1f} MB/s of text",
                    flush=True,
                )
                key = f"fragment_take/{label}/batch{batch}x{concurrency}"
                logger.log(
                    {
                        f"{key}/docs_per_second": docs_per_second,
                        f"{key}/text_mb_per_second": mb_per_second,
                    },
                    step=step,
                )
                step += 1

    if isinstance(logger, WandbLogger):
        logger.finish()


if __name__ == "__main__":
    main()
