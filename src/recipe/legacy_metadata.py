"""
Per-document metadata columns of a version 1/2 shard store (prepare.py), e.g. quality
scores; only reading is kept, for src/recipe/convert.py and src/recipe/convert_meta.py.
Columns are now keyed by Lance fragment instead (src/recipe/metadata.py).

    <store>/meta/<kind>/info.json       who made the column and with which settings
    <store>/meta/<kind>/<shard>.npy     one value per document, in the shard's stored order

The stored order is the order of data/<shard>/offsets.npy and row_ids.npy, so a
column lines up with a shard by position, and row_ids.npy maps it to Lance rows.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy

from ..tokenizer import ShardStore
from .legacy import read_shard_names

META = "meta"


def column_path(kind: str, shard: str) -> str:
    return f"{META}/{kind}/{shard}.npy"


def read_column(store: ShardStore, kind: str, shard: str) -> numpy.ndarray:
    return store.read_array(column_path(kind, shard))


def read_columns(
    store: ShardStore, kind: str, workers: int = 16
) -> dict[str, numpy.ndarray]:
    names = read_shard_names(store)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        columns = pool.map(lambda name: read_column(store, kind, name), names)
        return dict(zip(names, columns, strict=True))


def source_dataset(store: ShardStore) -> tuple[str, int]:
    """
    The URI and version of the Lance dataset the store was prepared from. Row addresses
    are only valid within that version
    """
    metadata = store.read_json("metadata.json")

    if metadata is None:
        raise FileNotFoundError(f"no metadata.json in {store.uri}")

    # Check for the file itself, not metadata's layout: layout is prepare.py's resume
    # fingerprint and changes with how shards are made, even when they still carry row_ids.
    # Every shard of a store is made with the same settings, so the first one tells
    if not store.has_row_ids(read_shard_names(store)[0]):
        raise ValueError(f"{store.uri} has no row_ids; rerun prepare.py")

    version = metadata["dataset_version"]

    if not isinstance(version, int):
        raise TypeError(f"{store.uri} metadata.json has no integer dataset_version")

    return str(metadata["dataset"]), version


def source_fragment_ids(store: ShardStore) -> list[int]:
    manifest = store.read_json("manifest.json")

    if manifest is None:
        raise FileNotFoundError(f"no manifest.json in {store.uri}")

    fragments = manifest["fragments"]

    if not isinstance(fragments, list):
        raise TypeError(f"manifest.json in {store.uri} lists no fragments")

    return [int(fragment["fragment_id"]) for fragment in fragments]
