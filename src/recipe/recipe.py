"""
The compiled recipe, version 3: which documents of which Lance datasets to train on, in
what phases. Training reads the documents' text straight from the datasets (or from a
local copy of them, src/recipe/cache.py) and tokenizes it on the fly, so a recipe needs
no prepared token shards.

A recipe directory holds recipe.json plus one selection per (phase, cursor, fragment):

    <recipe>/recipe.json
    <recipe>/compiler.py                                    the compiler that wrote it
    <recipe>/selections/<phase>/<cursor>/<fragment>.npy     sorted unique uint32 rows

A recipe is a list of phases, trained in order. A phase is a set of cursors mixed
uniformly at random; a cursor is a selection of documents of one Lance dataset at one
version. A document is a row of a fragment, named by its physical offset inside the
fragment: the low 32 bits of Lance's _rowaddr (fragment_id << 32 | offset). Physical,
so a fragment's deleted rows never shift the others. Row addresses only stay valid
within one dataset version, so every cursor pins its version.

recipe.json only names things, every per-document array lives in a selection file, so
the JSON stays small at any scale. Its token counts are exact when the recipe was
converted from a version 2 recipe (whose shards held the tokens) and estimates when a
compiler wrote it from character counts: tokens_estimated says which.

A cursor marked repeat holds extra copies of documents some non-repeat cursor already
selects.

A document is trained on as [BOS, tokenizer(text), EOS], the same tokens prepare.py
stored for version 2 recipes; rows whose text is empty or null are skipped, as
prepare.py skipped them, so they are never selected.
"""

import dataclasses
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy

from ..tokenizer import ShardStore

RECIPE_VERSION = 3
RECIPE_FILE = "recipe.json"
COMPILER_FILE = "compiler.py"
TEXT_COLUMN = "text"
# Selection files written at once by write_recipe
WRITE_WORKERS = 32

# Names become path components of the selection files
NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")

# Physical row offsets inside one fragment, sorted and unique
type Selection = numpy.ndarray[tuple[int], numpy.dtype[numpy.uint32]]
# Lance _rowaddr values: fragment_id << 32 | offset
type RowAddresses = numpy.ndarray[tuple[int], numpy.dtype[numpy.uint64]]


@dataclass(frozen=True)
class FragmentSelection:
    fragment_id: int
    # Path of the selection file, relative to the recipe directory
    selection: str
    tokens: int
    documents: int


@dataclass(frozen=True)
class Cursor:
    name: str
    source: str
    # The Lance dataset and the version its row addresses belong to
    dataset: str
    dataset_version: int
    repeat: bool
    tokens: int
    documents: int
    fragments: list[FragmentSelection]
    text_column: str = TEXT_COLUMN


@dataclass(frozen=True)
class Phase:
    name: str
    tokens: int
    documents: int
    cursors: list[Cursor]


@dataclass(frozen=True)
class Recipe:
    version: int
    seed: int
    tokenizer: str
    # False when every token count is exact
    tokens_estimated: bool
    total_tokens: int
    repeated_tokens: int
    phases: list[Phase]
    # What wrote the recipe: a compiler's module, git commit and arguments, or the
    # converter and the version 2 recipe it converted
    compiler: dict[str, Any] | None = None
    # Where the recipe was loaded from; not part of recipe.json
    uri: str = ""

    def sources(self) -> list[str]:
        return sorted(
            {cursor.source for phase in self.phases for cursor in phase.cursors}
        )

    def to_dict(self) -> dict[str, Any]:
        content = dataclasses.asdict(self)
        del content["uri"]
        return content

    @staticmethod
    def from_dict(content: Mapping[str, Any], uri: str = "") -> Recipe:
        if content["version"] != RECIPE_VERSION:
            raise ValueError(
                f"recipe {uri} is version {content['version']}, expected "
                f"{RECIPE_VERSION}; convert it with python -m src.recipe.convert"
            )

        return Recipe(
            version=content["version"],
            seed=content["seed"],
            tokenizer=content["tokenizer"],
            tokens_estimated=content["tokens_estimated"],
            total_tokens=content["total_tokens"],
            repeated_tokens=content["repeated_tokens"],
            phases=[
                Phase(
                    name=phase["name"],
                    tokens=phase["tokens"],
                    documents=phase["documents"],
                    cursors=[
                        Cursor(
                            name=cursor["name"],
                            source=cursor["source"],
                            dataset=cursor["dataset"],
                            dataset_version=cursor["dataset_version"],
                            repeat=cursor["repeat"],
                            tokens=cursor["tokens"],
                            documents=cursor["documents"],
                            fragments=[
                                FragmentSelection(**fragment)
                                for fragment in cursor["fragments"]
                            ],
                            text_column=cursor["text_column"],
                        )
                        for cursor in phase["cursors"]
                    ],
                )
                for phase in content["phases"]
            ],
            compiler=content.get("compiler"),
            uri=uri,
        )


def load_recipe(uri: str) -> Recipe:
    store = ShardStore(uri)
    content = store.read_json(RECIPE_FILE)

    if content is None:
        raise FileNotFoundError(f"no {RECIPE_FILE} in {store.uri}")

    return Recipe.from_dict(content, uri=store.uri)


def read_selection(recipe: Recipe, fragment: FragmentSelection) -> Selection:
    selection = ShardStore(recipe.uri).read_array(fragment.selection)

    if selection.dtype != numpy.uint32 or selection.size != fragment.documents:
        raise ValueError(
            f"{recipe.uri}/{fragment.selection} holds {selection.size} {selection.dtype} "
            f"rows, recipe.json says {fragment.documents} uint32"
        )

    return selection


def recipe_sha256(recipe: Recipe) -> str:
    """
    sha256 of recipe.json's content (keys sorted), whatever its formatting: names one
    exact recipe, e.g. in a list of the recipes another was compiled to avoid
    """
    text = json.dumps(recipe.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def selections_sha256(
    cursors: Iterable[tuple[str, str, str, int, Mapping[int, Selection]]],
) -> str:
    """
    sha256 of the documents a recipe selects: for each (phase, cursor, dataset,
    dataset_version, {fragment_id: rows}) in recipe order, the names, then every
    fragment's id and rows in ascending fragment order. Two recipes with the same
    digest train on the same documents in the same cursors, whatever else recipe.json
    records. read_selections_sha256 recomputes it from a written recipe
    """
    digest = hashlib.sha256()

    for phase, cursor, dataset, version, selections in cursors:
        digest.update(f"{phase}\0{cursor}\0{dataset}\0{version}\0".encode())

        for fragment_id in sorted(selections):
            rows = numpy.ascontiguousarray(selections[fragment_id], dtype="<u4")
            digest.update(numpy.array([fragment_id, rows.size], dtype="<u8").tobytes())
            digest.update(rows.tobytes())

    return digest.hexdigest()


def read_selections_sha256(recipe: Recipe) -> str:
    """selections_sha256 of a written recipe, read from its selection files"""
    return selections_sha256(
        (
            phase.name,
            cursor.name,
            cursor.dataset,
            cursor.dataset_version,
            {
                fragment.fragment_id: read_selection(recipe, fragment)
                for fragment in cursor.fragments
            },
        )
        for phase in recipe.phases
        for cursor in phase.cursors
    )


def selection_path(phase: str, cursor: str, fragment_id: int) -> str:
    return f"selections/{phase}/{cursor}/{fragment_id}.npy"


def row_addresses(fragment_id: int, rows: numpy.ndarray) -> RowAddresses:
    """
    Lance _rowaddr of the given physical rows of a fragment
    """
    return (numpy.uint64(fragment_id) << numpy.uint64(32)) | rows.astype(numpy.uint64)


def split_row_addresses(addresses: numpy.ndarray) -> tuple[numpy.ndarray, Selection]:
    """
    (fragment ids, physical rows) of Lance _rowaddr values
    """
    addresses = addresses.astype(numpy.uint64)
    fragment_ids = (addresses >> numpy.uint64(32)).astype(numpy.int64)
    rows = (addresses & numpy.uint64(0xFFFFFFFF)).astype(numpy.uint32)
    return fragment_ids, rows


def write_recipe(
    uri: str,
    recipe: Recipe,
    selections: Mapping[tuple[str, str, int], Selection],
    compiler_source: str | None = None,
) -> Recipe:
    """
    Writes a recipe: its selections, keyed by (phase, cursor, fragment_id), then
    compiler.py, then recipe.json last as the commit point. A recipe names a run's
    data, so an existing one is never overwritten. Checks first that the selections
    match recipe.json and that unique cursors share no document
    """
    check_recipe(recipe, selections)
    store = ShardStore(uri)

    if store.read_json(RECIPE_FILE) is not None:
        raise FileExistsError(f"{store.uri} already holds a recipe; pick a new one")

    # One file per fragment, thousands for a recipe over every Dolma source, and on
    # S3 each write is a few requests (write, then move into place): in parallel.
    # recipe.json, the commit point, is still written only once all are in place
    with ThreadPoolExecutor(max_workers=WRITE_WORKERS) as pool:
        list(
            pool.map(
                lambda item: store.write_array(selection_path(*item[0]), item[1]),
                selections.items(),
            )
        )

    if compiler_source is not None:
        store.write_text(COMPILER_FILE, compiler_source)

    store.write_json(RECIPE_FILE, recipe.to_dict())
    return dataclasses.replace(recipe, uri=store.uri)


def check_recipe(
    recipe: Recipe, selections: Mapping[tuple[str, str, int], Selection]
) -> None:
    """
    Every count in recipe.json adds up and matches its selection, every selection is
    sorted and unique, unique cursors never share a document (across all phases, so
    every document is counted once), and repeat cursors only copy documents a unique
    cursor holds
    """
    if recipe.version != RECIPE_VERSION:
        raise ValueError(f"recipe version {recipe.version}, not {RECIPE_VERSION}")

    if not recipe.phases:
        raise ValueError("recipe has no phases")

    expected: set[tuple[str, str, int]] = set()
    unique: dict[tuple[str, int, int], list[Selection]] = {}
    repeats: list[tuple[str, tuple[str, int, int], Selection]] = []
    phase_names = [phase.name for phase in recipe.phases]

    if len(set(phase_names)) != len(phase_names):
        raise ValueError(f"phase names repeat: {phase_names}")

    for phase in recipe.phases:
        _check_name(phase.name)

        if not phase.cursors:
            raise ValueError(f"phase {phase.name} has no cursors")

        cursor_names = [cursor.name for cursor in phase.cursors]

        if len(set(cursor_names)) != len(cursor_names):
            raise ValueError(f"phase {phase.name} repeats cursor names: {cursor_names}")

        _check_sum(phase.name, phase.tokens, [c.tokens for c in phase.cursors])
        _check_sum(phase.name, phase.documents, [c.documents for c in phase.cursors])

        for cursor in phase.cursors:
            label = f"{phase.name}/{cursor.name}"
            _check_name(cursor.name)

            if not cursor.fragments:
                raise ValueError(f"cursor {label} selects no documents")

            _check_sum(label, cursor.tokens, [f.tokens for f in cursor.fragments])
            _check_sum(label, cursor.documents, [f.documents for f in cursor.fragments])
            fragment_ids = [fragment.fragment_id for fragment in cursor.fragments]

            if fragment_ids != sorted(set(fragment_ids)):
                raise ValueError(f"cursor {label} lists fragments out of order")

            for fragment in cursor.fragments:
                key = (phase.name, cursor.name, fragment.fragment_id)
                expected.add(key)

                if fragment.selection != selection_path(*key):
                    raise ValueError(f"cursor {label}: unexpected {fragment.selection}")

                rows = selections.get(key)

                if rows is None:
                    raise ValueError(f"no selection for {fragment.selection}")

                _check_rows(fragment.selection, rows, fragment.documents)
                document_key = (
                    cursor.dataset,
                    cursor.dataset_version,
                    fragment.fragment_id,
                )

                if cursor.repeat:
                    repeats.append((label, document_key, rows))
                else:
                    unique.setdefault(document_key, []).append(rows)

    extra = set(selections) - expected
    if extra:
        raise ValueError(f"selections recipe.json doesn't name: {sorted(extra)[:3]}")

    _check_sum("recipe", recipe.total_tokens, [p.tokens for p in recipe.phases])
    repeated = sum(
        cursor.tokens
        for phase in recipe.phases
        for cursor in phase.cursors
        if cursor.repeat
    )
    if repeated != recipe.repeated_tokens:
        raise ValueError(
            f"repeated_tokens is {recipe.repeated_tokens}, repeat cursors hold {repeated}"
        )

    merged: dict[tuple[str, int, int], Selection] = {}

    for key, parts in unique.items():
        rows = numpy.concatenate(parts)
        merged[key] = numpy.unique(rows)

        if merged[key].size != rows.size:
            raise ValueError(f"unique cursors share documents of fragment {key}")

    for label, key, rows in repeats:
        held = merged.get(key)

        if held is None or not numpy.isin(rows, held).all():
            raise ValueError(
                f"repeat cursor {label} copies documents of fragment {key} that no "
                "unique cursor selects"
            )


def _check_rows(name: str, rows: numpy.ndarray, documents: int) -> None:
    if rows.dtype != numpy.uint32 or rows.ndim != 1:
        raise ValueError(f"{name} is {rows.dtype} {rows.shape}, not 1-d uint32")

    if rows.size != documents:
        raise ValueError(f"{name} holds {rows.size} rows, recipe.json says {documents}")

    # Pairwise, not numpy.diff: diff wraps around on unsigned values
    if rows.size == 0 or numpy.any(rows[1:] <= rows[:-1]):
        raise ValueError(f"{name} is empty or not sorted and unique")


def _check_sum(label: str, total: int, parts: list[int]) -> None:
    if total != sum(parts):
        raise ValueError(f"{label} says {total}, its parts add up to {sum(parts)}")


def _check_name(name: str) -> None:
    # "." and ".." pass the pattern but would walk the selection paths
    if not NAME_PATTERN.match(name) or name in (".", ".."):
        raise ValueError(
            f"name {name!r} may only use letters, digits, '.', '_' and '-'"
        )
