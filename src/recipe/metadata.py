"""
Per-document metadata columns of a Lance dataset, e.g. quality scores, one file per
fragment of the dataset. Scorers (scorers/harness.py) write them, compilers read them.
A column lives under a meta root, keyed by the dataset's URI the way src/recipe/cache.py
keys its copies, so every recipe over a dataset shares one column of each kind:

    <root>/<bucket>/<dataset key>/<kind>/info.json             scorer settings, dataset
                                                               and dataset_version
    <root>/<bucket>/<dataset key>/<kind>/<fragment_id>.npy     one value per physical row
    <root>/<bucket>/<dataset key>/<kind>/records/<run>.json    each run that wrote to it:
                                                               git commit, argv, fragments
    <root>/<bucket>/<dataset key>/<kind>/records/<run>.py      the scorer's code then

Element r of <fragment_id>.npy is the document at physical offset r of the fragment,
_rowaddr fragment_id << 32 | r, the address a version 3 recipe selects by. So a column
needs no join: a recipe's selection of a fragment indexes its column file directly.

A row the column has no value for holds FILL (NaN, or 0 for other dtypes): a row Lance
deleted, or, in a column converted from a shard store (convert_meta.py), a row with
empty text, which prepare.py dropped. Compilers only ever select rows with text
(text_length > 0), so the fill is never read as a value.

Which fragments a column covers is the scorer's --fragments: the first K fragments of
shuffled_fragment_ids(dataset, seed), the order prepare.py took fragments in. A larger
K later only scores the fragments still missing. Columns are only valid within the
dataset version in info.json, so a run on another version is refused, as is one with
other scorer settings: those need a new kind.
"""

import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy
from lance import LanceDataset

from ..tokenizer import RowIds, ShardStore, shuffled_fragment_ids

DEFAULT_ROOT = "s3://mix-and-match/meta"
INFO_FILE = "info.json"
RECORDS = "records"

# Rows of a fragment are addressed by the low 32 bits of _rowaddr
OFFSET_BITS = 32
# Flock S3 drops requests under load (timeouts, HTTP 499/502); a column's reads and
# writes are each retried this many times, waiting RETRY_SECONDS, then twice as long
RETRIES = 5
RETRY_SECONDS = 10.0


def retry[T](function: Callable[[], T], what: str, retries: int = RETRIES) -> T:
    """
    function(), again after an OSError (pyarrow's S3 errors), up to retries more times
    """
    for attempt in range(retries + 1):
        try:
            return function()
        except OSError as error:
            if attempt == retries:
                raise

            delay = RETRY_SECONDS * 2**attempt
            print(f"{what}: {error}; retrying in {delay:.0f} s", flush=True)
            time.sleep(delay)

    raise AssertionError("unreachable")


def column_uri(root: str, dataset: str, kind: str) -> str:
    """
    Where a dataset's column of kind lives under root: the dataset's URI without its
    scheme, e.g. s3://flock-datasets/dolma-v1_7/wiki/train ->
    <root>/flock-datasets/dolma-v1_7/wiki/train/<kind>
    """
    key = dataset.split("://", 1)[-1].strip("/")
    return f"{root.rstrip('/')}/{key}/{kind}"


def fill_value(dtype: numpy.dtype) -> object:
    return numpy.nan if numpy.issubdtype(dtype, numpy.floating) else 0


class Column:
    """
    One kind of one dataset: its info and per-fragment files
    """

    def __init__(self, root: str, dataset: str, kind: str) -> None:
        self.dataset = dataset
        self.kind = kind
        self.store = ShardStore(column_uri(root, dataset, kind))

    @property
    def uri(self) -> str:
        return self.store.uri

    def info(self) -> dict[str, object] | None:
        return retry(lambda: self.store.read_json(INFO_FILE), f"{self.uri} info")

    def ensure_info(self, info: Mapping[str, object]) -> None:
        """
        Fragments are skipped by name, so refuse to mix fragments made with different
        settings or of another dataset version. A new scorer or new settings need a
        new kind
        """
        existing = self.info()

        if existing is None:
            retry(
                lambda: self.store.write_json(INFO_FILE, dict(info)),
                f"{self.uri} info",
            )
        elif existing != dict(info):
            raise ValueError(
                f"{self.uri}/{INFO_FILE} holds {existing}, not {dict(info)}; "
                "use a new kind"
            )

    def has_fragment(self, fragment_id: int) -> bool:
        return retry(
            lambda: self.store.has_array(f"{fragment_id}.npy"),
            f"{self.uri} fragment {fragment_id}",
        )

    def missing(self, fragment_ids: Iterable[int], workers: int = 16) -> list[int]:
        fragment_ids = list(fragment_ids)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            present = list(pool.map(self.has_fragment, fragment_ids))

        return [i for i, there in zip(fragment_ids, present, strict=True) if not there]

    def read_fragment(self, fragment_id: int) -> numpy.ndarray:
        return retry(
            lambda: self.store.read_array(f"{fragment_id}.npy"),
            f"{self.uri} fragment {fragment_id}",
        )

    def read_fragments(
        self, fragment_ids: Iterable[int], workers: int = 16
    ) -> dict[int, numpy.ndarray]:
        fragment_ids = list(fragment_ids)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            columns = pool.map(self.read_fragment, fragment_ids)
            return dict(zip(fragment_ids, columns, strict=True))

    def write_fragment(
        self, fragment_id: int, values: numpy.ndarray, physical_rows: int
    ) -> None:
        if values.ndim != 1 or values.size != physical_rows:
            raise ValueError(
                f"{self.kind} of fragment {fragment_id} has shape {values.shape}, "
                f"but the fragment has {physical_rows} physical rows"
            )

        retry(
            lambda: self.store.write_array(f"{fragment_id}.npy", values),
            f"{self.uri} fragment {fragment_id}",
        )

    def write_record(self, name: str, record: Mapping[str, object], code: str) -> None:
        retry(
            lambda: self.store.write_json(f"{RECORDS}/{name}.json", dict(record)),
            f"{self.uri} record",
        )
        retry(
            lambda: self.store.write_text(f"{RECORDS}/{name}.py", code),
            f"{self.uri} record",
        )


def physical_rows(dataset: LanceDataset, fragment_ids: Iterable[int]) -> dict[int, int]:
    """
    Rows of each fragment before deletions, the length of its column. From the
    manifest, no data read
    """
    rows = {}

    for fragment_id in fragment_ids:
        fragment = dataset.get_fragment(fragment_id)

        if fragment is None:
            raise ValueError(f"fragment {fragment_id} does not exist")

        rows[fragment_id] = int(fragment.metadata.physical_rows)

    return rows


def scored_fragment_ids(
    dataset: LanceDataset, count: int | None, seed: int
) -> list[int]:
    """
    The first count fragments (all for None) in prepare.py's shuffled order
    """
    order = shuffled_fragment_ids(dataset, seed)

    if count is not None and not 0 < count <= len(order):
        raise ValueError(f"--fragments {count}: the dataset has {len(order)} fragments")

    return order if count is None else order[:count]


def split_addresses(addresses: RowIds) -> tuple[numpy.ndarray, numpy.ndarray]:
    """
    The fragment id and physical offset of every row address
    """
    addresses = numpy.asarray(addresses).astype(numpy.uint64)
    fragment_ids = (addresses >> numpy.uint64(OFFSET_BITS)).astype(numpy.int64)
    offsets = (addresses & numpy.uint64(2**OFFSET_BITS - 1)).astype(numpy.int64)
    return fragment_ids, offsets


def split_by_fragment(
    addresses: RowIds, values: numpy.ndarray, rows: Mapping[int, int]
) -> dict[int, numpy.ndarray]:
    """
    Values keyed by row address -> one full-length array per fragment of rows, the
    fill where no address gave a value. Every address must be in one of rows'
    fragments, each once. One sort, so it stays fast for hundreds of fragments
    """
    fragment_of, offsets = split_addresses(addresses)
    order = numpy.argsort(fragment_of, kind="stable")
    sorted_fragments = fragment_of[order]
    columns = {}
    covered = 0

    for fragment_id, physical in rows.items():
        first, last = numpy.searchsorted(
            sorted_fragments, [fragment_id, fragment_id + 1]
        )
        mine = order[first:last]
        fragment_offsets = offsets[mine]

        if fragment_offsets.size and fragment_offsets.max() >= physical:
            raise ValueError(
                f"fragment {fragment_id} has {physical} rows, got offset "
                f"{fragment_offsets.max()}"
            )

        column = numpy.full(physical, fill_value(values.dtype), dtype=values.dtype)
        column[fragment_offsets] = values[mine]

        if numpy.unique(fragment_offsets).size != fragment_offsets.size:
            raise ValueError(f"fragment {fragment_id} has a row address twice")

        columns[fragment_id] = column
        covered += mine.size

    if covered != fragment_of.size:
        raise ValueError(
            f"{fragment_of.size - covered} row addresses are outside fragments "
            f"{sorted(rows)}"
        )

    return columns


def scan_columns(
    dataset: LanceDataset,
    fragment_ids: Iterable[int],
    columns: list[str],
    workers: int = 16,
    on_fragment: Callable[[int], None] | None = None,
) -> tuple[RowIds, dict[str, numpy.ndarray]]:
    """
    The row addresses and values of every row of the given fragments, in scan order.
    Lance reads release the GIL, so threads overlap the fragment reads. on_fragment is
    called on the calling thread with each fragment's row count, in fragment order, as
    the fragments finish
    """

    def scan(fragment_id: int) -> tuple[RowIds, dict[str, numpy.ndarray]]:
        fragment = dataset.get_fragment(fragment_id)

        if fragment is None:
            raise ValueError(f"fragment {fragment_id} does not exist")

        table = fragment.to_table(columns=columns, with_row_address=True)
        addresses = table.column("_rowaddr").to_numpy().astype(numpy.int64)
        values = {
            column: table.column(column).to_numpy(zero_copy_only=False)
            for column in columns
        }
        return addresses, values

    parts: list[tuple[RowIds, dict[str, numpy.ndarray]]] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # map yields in fragment_ids order however the threads finish
        for part in pool.map(scan, fragment_ids):
            parts.append(part)

            if on_fragment is not None:
                on_fragment(part[0].size)

    addresses = numpy.concatenate([part[0] for part in parts])
    values = {
        column: numpy.concatenate([part[1][column] for part in parts])
        for column in columns
    }
    return addresses, values
