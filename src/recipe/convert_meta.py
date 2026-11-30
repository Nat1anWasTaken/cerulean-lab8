"""
Convert the meta/<kind>/ columns of version 1/2 shard stores (prepare.py) into
per-fragment metadata columns of their Lance datasets (src/recipe/metadata.py), so
compiling from Lance doesn't have to score them again:

    python -m src.recipe.convert_meta \\
        --store s3://mix-and-match/sources/dolma-v1_7-wiki-llama3 \\
        --store s3://mix-and-match/sources/dolma-v1_7-wiki-llama3-150b

A store's column has one value per stored document, in the shard's order, and the
shard's row_ids.npy has each document's _rowaddr, so the value of every document lands
at its fragment and physical offset. A store holds whole fragments, so every fragment
it covers gets a complete file; the rows prepare.py dropped (empty text) get the fill,
which compilers never read (see metadata.py).

Several stores of one dataset (a 30B and a 150B store) share their first fragments.
Their columns of a kind must then agree there, value for value, and info.json too
(Column.ensure_info): the second store only adds the fragments the first lacked.

Checks, beyond the shapes: every document's row address is in a fragment the store
lists, at most once, and --verify-uncovered rows that got no value, per store, have
empty text in the dataset.

One wandb run per store, prepare-meta-<store name>.
"""

import argparse
import functools
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy
import pyarrow.fs

from ..documents import take_texts
from ..loggers import WandbLogger
from ..tokenizer import ShardStore, open_dataset
from .compile import _git
from .legacy import read_shard_names
from .legacy_metadata import (
    META,
    read_columns,
    source_dataset,
    source_fragment_ids,
)
from .metadata import (
    DEFAULT_ROOT,
    OFFSET_BITS,
    Column,
    physical_rows,
    split_addresses,
    split_by_fragment,
)

WANDB_PROJECT = "lab7-data-curation"
SCORER_FILE = "scorer.py"
RECORD_FILE = "record.json"


def store_kinds(store: ShardStore) -> list[str]:
    """
    The kinds under the store's meta/ with an info.json
    """
    selector = pyarrow.fs.FileSelector(
        str(store.root / META), recursive=False, allow_not_found=True
    )
    return sorted(
        info.base_name
        for info in store.filesystem.get_file_info(selector)
        if info.type == pyarrow.fs.FileType.Directory
        and store.read_json(f"{META}/{info.base_name}/info.json") is not None
    )


def read_text_file(store: ShardStore, name: str) -> str | None:
    if not store.has_array(name):
        return None

    with store.filesystem.open_input_stream(str(store.root / name)) as stream:
        return stream.read().decode()


def same_values(a: numpy.ndarray, b: numpy.ndarray) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False

    if numpy.issubdtype(a.dtype, numpy.floating):
        return bool(numpy.array_equal(a, b, equal_nan=True))

    return bool(numpy.array_equal(a, b))


def write_fragment(
    column: Column, uri: str, rows: dict[int, int], item: tuple[int, numpy.ndarray]
) -> bool:
    """
    Writes one fragment's values, or checks them against the file another store
    already wrote. True if written
    """
    fragment_id, values = item

    if column.has_fragment(fragment_id):
        if not same_values(column.read_fragment(fragment_id), values):
            raise ValueError(
                f"{column.uri}/{fragment_id}.npy differs from {uri} meta/{column.kind}; "
                f"two stores disagree on fragment {fragment_id}"
            )

        return False

    column.write_fragment(fragment_id, values, rows[fragment_id])
    return True


def convert_store(
    uri: str, root: str, kinds: list[str] | None, verify: int, workers: int
) -> dict[str, float]:
    start = time.perf_counter()
    store = ShardStore(uri)
    dataset_uri, version = source_dataset(store)
    fragment_ids = source_fragment_ids(store)
    dataset = open_dataset(dataset_uri, version)
    rows = physical_rows(dataset, fragment_ids)
    names = read_shard_names(store)
    kinds = store_kinds(store) if kinds is None else kinds

    with ThreadPoolExecutor(max_workers=workers) as pool:
        addresses = numpy.concatenate(list(pool.map(store.read_row_ids, names)))

    # Which physical rows got a value: rows laid end to end, fragment by fragment
    fragment_list = list(rows)
    starts = numpy.cumsum([0, *rows.values()])[:-1]
    fragment_of, offsets = split_addresses(addresses)
    # fragment_list is in shuffled order, so search it through its sort order
    fragment_array = numpy.array(fragment_list)
    sorter = numpy.argsort(fragment_array)
    found = numpy.searchsorted(fragment_array, fragment_of, sorter=sorter)
    position = sorter[numpy.minimum(found, sorter.size - 1)]

    if not numpy.array_equal(fragment_array[position], fragment_of):
        raise ValueError(f"{uri}: row_ids point outside the fragments it lists")

    covered = numpy.zeros(sum(rows.values()), dtype=numpy.bool_)
    covered[starts[position] + offsets] = True

    stats: dict[str, float] = {
        "convert_meta/documents": addresses.size,
        "convert_meta/fragments": len(fragment_ids),
        "convert_meta/physical_rows": covered.size,
        "convert_meta/uncovered_rows": int(covered.size - covered.sum()),
    }
    print(
        f"{uri}: {dataset_uri} @ {version}, {len(fragment_ids)} fragments, "
        f"{addresses.size:,} documents of {covered.size:,} physical rows, kinds {kinds}",
        flush=True,
    )

    # Rows without a value must be the empty ones prepare.py dropped
    uncovered = numpy.flatnonzero(~covered)
    if uncovered.size and verify:
        random_generator = numpy.random.default_rng(0)
        sample = numpy.sort(
            random_generator.choice(
                uncovered, min(verify, uncovered.size), replace=False
            )
        )
        fragment_index = numpy.searchsorted(starts, sample, side="right") - 1
        sample_addresses = (
            numpy.array(fragment_list, dtype=numpy.uint64)[fragment_index]
            << numpy.uint64(OFFSET_BITS)
        ) + (sample - starts[fragment_index]).astype(numpy.uint64)
        texts = take_texts(dataset, sample_addresses, "text")
        not_empty = [t for t in texts if t]

        if not_empty:
            raise ValueError(
                f"{uri}: {len(not_empty)} of {len(texts)} sampled rows without a "
                f"value have text, e.g. {not_empty[0][:80]!r}"
            )

        stats["convert_meta/verified_uncovered"] = len(texts)

    path = Path(__file__)
    status = _git(path.parent, "status", "--porcelain")

    for kind in kinds:
        info = store.read_json(f"{META}/{kind}/info.json")
        assert info is not None

        if (info.get("dataset"), info.get("dataset_version")) != (dataset_uri, version):
            raise ValueError(
                f"{uri} meta/{kind} is of {info.get('dataset')} @ "
                f"{info.get('dataset_version')}, the store of {dataset_uri} @ {version}"
            )

        values = numpy.concatenate(list(read_columns(store, kind, workers).values()))
        by_fragment = split_by_fragment(addresses, values, rows)
        column = Column(root, dataset_uri, kind)
        column.ensure_info(info)

        with ThreadPoolExecutor(max_workers=min(workers, 32)) as pool:
            wrote = list(
                pool.map(
                    functools.partial(write_fragment, column, uri, rows),
                    by_fragment.items(),
                )
            )

        written = [f for f, new in zip(by_fragment, wrote, strict=True) if new]
        record = {
            "module": "src.recipe.convert_meta",
            "git_commit": _git(path.parent, "rev-parse", "HEAD"),
            "git_dirty": None if status is None else bool(status),
            "argv": sys.argv[1:],
            "converted_from": uri,
            # Who scored the store's column, as the store recorded it
            "original_record": store.read_json(f"{META}/{kind}/{RECORD_FILE}"),
            "fragments": written,
            "fragments_already_there": [f for f in by_fragment if f not in written],
        }
        code = read_text_file(store, f"{META}/{kind}/{SCORER_FILE}") or ""
        column.write_record(
            f"convert-{uri.rstrip('/').rsplit('/', 1)[-1]}", record, code
        )
        stats[f"convert_meta/{kind}/fragments_written"] = len(written)
        print(
            f"  {kind}: {len(written)} fragments written, "
            f"{len(by_fragment) - len(written)} already there (equal) -> {column.uri}",
            flush=True,
        )

    stats["convert_meta/seconds"] = time.perf_counter() - start
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store", action="append", required=True)
    parser.add_argument("--meta", default=DEFAULT_ROOT, help="meta root")
    parser.add_argument(
        "--kind", action="append", help="default: every kind in the store's meta/"
    )
    parser.add_argument("--verify-uncovered", type=int, default=64)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--no-wandb", action="store_true", help="log to console only")
    arguments = parser.parse_args()

    for uri in arguments.store:
        stats = convert_store(
            uri,
            arguments.meta,
            arguments.kind,
            arguments.verify_uncovered,
            arguments.workers,
        )

        if not arguments.no_wandb:
            name = uri.rstrip("/").rsplit("/", 1)[-1]
            logger = WandbLogger(
                WANDB_PROJECT, f"prepare-meta-{name}", {**vars(arguments), "store": uri}
            )
            logger.log(stats, step=0)
            logger.finish()


if __name__ == "__main__":
    main()
