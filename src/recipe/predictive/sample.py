"""
A uniform sample of each Dolma v1.7 source's clean documents, with their text, for
score_models.py to score under every model of the pool.

It reads version 2 shard stores from the old prepare.py (through src/recipe/legacy.py
and legacy_metadata.py), which is what predictive/samples/dolma-v1_7-25k was drawn
from, so the same arguments still reproduce that sample.

    uv run python -m src.recipe.predictive.sample \\
        --store-template 's3://<bucket>/sources/dolma-v1_7-{source}-llama3-150b' \\
        --documents 25000 --output /work/.../predictive/samples/dolma-v1_7-25k

Per source, in WEIGHTS order (one random generator, seeded by --seed, so the same
arguments give the same sample):

  1. the eligible documents: no Paloma match (meta/paloma_decontamination == 0, as the
     compilers keep) and at least --min-tokens text tokens, since a few-token document's
     loss ranks the models mostly by noise
  2. --documents of them, uniformly at random by document (not by token): the classifier
     labels documents, and the compiler ranks documents within a source
  3. their text, taken from the source's Lance dataset by row address (row_ids.npy), cut
     to its first --max-bytes UTF-8 bytes at a character boundary. Every model scores
     the same cut text, so their losses compare on equal terms

Output, one file per source plus a manifest:

    <output>/<source>.parquet   shard, index (position in the shard), row_address,
                                tokens (the store's text tokens), bytes (whole text),
                                text (cut), cut_bytes
    <output>/manifest.json      arguments, git commit, per-source counts

A source is skipped if its parquet exists, so an interrupted run picks up where it
stopped (the generator still draws every source's sample, so the rest stay the same).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy
import pyarrow as pa
import pyarrow.parquet as pq

from ...tokenizer import ShardStore, open_dataset
from ..compile import compiler_record
from ..compilers.dolma_v1_7 import PLACEHOLDER, WEIGHTS
from ..legacy import read_shard_names
from ..legacy_metadata import read_columns, source_dataset

# Tokens a stored document has around its text: [BOS, text, EOS] (prepare.py's format)
SPECIAL_TOKENS = 2
TAKE_BATCH = 4096


def cut_text(text: str, max_bytes: int) -> str:
    """The longest prefix of text within max_bytes UTF-8 bytes, ending on a character"""
    encoded = text.encode()

    if len(encoded) <= max_bytes:
        return text

    return encoded[:max_bytes].decode(errors="ignore")


def choose(
    eligible: dict[str, numpy.ndarray], count: int, generator: numpy.random.Generator
) -> list[tuple[str, numpy.ndarray]]:
    """
    count documents uniformly without replacement from the eligible positions of every
    shard, as (shard, sorted positions) in shard order
    """
    names = list(eligible)
    sizes = numpy.array([eligible[name].size for name in names], dtype=numpy.int64)
    total = int(sizes.sum())
    picks = numpy.sort(generator.choice(total, size=min(count, total), replace=False))
    # Global pick -> (shard, index into that shard's eligible positions)
    starts = numpy.concatenate([[0], numpy.cumsum(sizes)])
    shard_of = numpy.searchsorted(starts, picks, side="right") - 1
    chosen = []

    for shard in numpy.unique(shard_of):
        local = picks[shard_of == shard] - starts[shard]
        chosen.append((names[shard], eligible[names[shard]][local]))

    return chosen


def read_document_lengths(store: ShardStore, workers: int) -> dict[str, numpy.ndarray]:
    """
    Token count of every document, per shard, from offsets.npy
    """
    names = read_shard_names(store)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        lengths = pool.map(lambda name: numpy.diff(store.read_offsets(name)), names)
        return dict(zip(names, lengths, strict=True))


def sample_source(
    name: str, uri: str, arguments: argparse.Namespace, generator: numpy.random.Generator
) -> pa.Table | None:
    store = ShardStore(uri)
    workers = arguments.workers
    lengths = read_document_lengths(store, workers)
    paloma = read_columns(store, arguments.paloma_kind, workers)
    eligible = {
        shard: numpy.flatnonzero(
            (paloma[shard] == 0)
            & (lengths[shard] - SPECIAL_TOKENS >= arguments.min_tokens)
        )
        for shard in lengths
    }
    eligible = {shard: positions for shard, positions in eligible.items() if positions.size}
    available = sum(positions.size for positions in eligible.values())
    # Drawn even when the output exists, so a resumed run draws the same later samples
    chosen = choose(eligible, arguments.documents, generator)
    path = Path(arguments.output) / f"{name}.parquet"

    if path.exists():
        print(f"{name}: {path} exists, skipped", flush=True)
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        row_ids = list(pool.map(lambda item: store.read_row_ids(item[0]), chosen))

    shards = numpy.concatenate(
        [numpy.full(positions.size, shard) for shard, positions in chosen]
    )
    positions = numpy.concatenate([positions for _, positions in chosen])
    addresses = numpy.concatenate(
        [ids[positions] for ids, (_, positions) in zip(row_ids, chosen, strict=True)]
    )
    tokens = numpy.concatenate(
        [lengths[shard][positions] for shard, positions in chosen]
    ) - SPECIAL_TOKENS

    dataset = open_dataset(*source_dataset(store))
    # Ascending addresses read each fragment's pages in order
    order = numpy.argsort(addresses, kind="stable")
    texts: list[str] = [""] * addresses.size

    def take(batch: numpy.ndarray) -> tuple[numpy.ndarray, list[str]]:
        table = dataset._take_rows(addresses[batch].tolist(), columns=["text"])
        return batch, table.column("text").to_pylist()

    batches = [order[start : start + TAKE_BATCH] for start in range(0, order.size, TAKE_BATCH)]

    with ThreadPoolExecutor(max_workers=min(workers, 8)) as pool:
        for batch, batch_texts in pool.map(take, batches):
            if len(batch_texts) != batch.size:
                raise ValueError(f"{name}: took {len(batch_texts)} rows for {batch.size}")
            for position, text in zip(batch, batch_texts, strict=True):
                texts[position] = text or ""

    full_bytes = numpy.array([len(text.encode()) for text in texts], dtype=numpy.int64)
    cut = [cut_text(text, arguments.max_bytes) for text in texts]
    cut_bytes = numpy.array([len(text.encode()) for text in cut], dtype=numpy.int64)

    if numpy.any(cut_bytes == 0):
        raise ValueError(f"{name}: {int(numpy.sum(cut_bytes == 0))} sampled texts are empty")

    table = pa.table(
        {
            "shard": pa.array(shards, type=pa.string()),
            "index": pa.array(positions, type=pa.int64()),
            "row_address": pa.array(addresses, type=pa.int64()),
            "tokens": pa.array(tokens, type=pa.int64()),
            "bytes": pa.array(full_bytes),
            "text": pa.array(cut, type=pa.large_string()),
            "cut_bytes": pa.array(cut_bytes),
        }
    )
    # Written whole under a temporary name, so an existing parquet is always complete
    temporary = path.with_suffix(".parquet.tmp")
    pq.write_table(table, temporary)
    temporary.rename(path)
    print(
        f"{name}: {table.num_rows:,} of {available:,} eligible documents, "
        f"{int((full_bytes > arguments.max_bytes).sum()):,} cut to {arguments.max_bytes} "
        f"bytes, {int(cut_bytes.sum()):,} bytes to score",
        flush=True,
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--store-template", required=True)
    parser.add_argument("--output", required=True, help="local directory")
    parser.add_argument("--documents", type=int, default=25_000, help="per source")
    parser.add_argument("--min-tokens", type=int, default=32)
    parser.add_argument("--max-bytes", type=int, default=8192)
    parser.add_argument("--paloma-kind", default="paloma_decontamination")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    arguments = parser.parse_args()

    if PLACEHOLDER not in arguments.store_template:
        raise ValueError(f"--store-template must contain {PLACEHOLDER}")

    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    generator = numpy.random.default_rng(arguments.seed)
    counts: dict[str, int] = {}
    start = time.monotonic()

    for name in WEIGHTS:
        uri = arguments.store_template.replace(PLACEHOLDER, name)
        table = sample_source(name, uri, arguments, generator)
        counts[name] = (
            table.num_rows
            if table is not None
            else pq.read_metadata(output / f"{name}.parquet").num_rows
        )

    manifest = {
        "record": compiler_record(main, Path(__file__).resolve(), arguments),
        "sources": counts,
        "seconds": time.monotonic() - start,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {sum(counts.values()):,} documents to {output}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
