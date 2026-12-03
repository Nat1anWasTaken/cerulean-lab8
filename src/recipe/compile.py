"""
The harness recipe compilers run in. A compiler is a Python file in
src/recipe/compilers/ that holds one recipe's rules as code; the recipe (version 3, see
recipe.py) is what it writes, for train.py --recipe. Rules are code, so a compiler can
do anything numpy can; this module handles the rest:

    from ..compile import Context, run

    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--dataset", required=True)

    def compile(context: Context) -> None:
        kind = "paloma_decontamination"
        source = context.open("fwedu", context.arguments.dataset, columns=[kind])
        clean = source.where(kind, lambda matches: matches == 0)
        context.phase("main")
        context.cursor("fwedu", clean.sample(context.budget()))

    if __name__ == "__main__":
        run(compile, add_arguments)

run() parses the common arguments (--output, --total-tokens, --margin, --seed,
--workers, --meta, --tokenizer, --run-name, --no-wandb) plus the compiler's own from
add_arguments, calls compile, then writes the recipe with a copy of the compiler's code
and the git commit it ran at. It then logs the compile to Flock (project lab8, run
--run-name, default prepare-<last component of --output>-<hash of the recipe URI>;
--no-wandb skips it): the arguments and recipe.json's compiler record as config, and
the tokens and documents of every cursor and phase and the compile's wall time as
metrics. Logging happens after the recipe is written and draws no random numbers, so it
can't change what a compile selects; --run-name and --no-wandb stay out of the compiler
record's arguments. If logging fails, the recipe stands: run() prints a warning and the
run's name, config and metrics as one JSON line, and still succeeds.

Sources are Lance datasets with per-fragment metadata columns under --meta
(metadata.py), written by the scorers. Every source needs text_length: a row is a
document if its text_length is above 0, and its tokens are estimated from it
(lengths.py), so the recipe's token counts are estimates (tokens_estimated). A source's
documents are those of the fragments its text_length column covers, the first K in
prepare.py's shuffled order; every other column a compiler reads must cover the same
fragments. To compile from more of a dataset, score more fragments.

Speed: a compiler reads per-fragment arrays, often on S3, where latency dominates.
Context.open_many opens every source at once, its fragments' columns in parallel too,
and reads the columns asked for in the same pass; Context.map runs other per-source
work on the same kind of thread pool. Selections (Docs) are sorted row arrays per
fragment, so every set operation and sample is a few numpy calls, however many
documents.

Determinism: one random generator, seeded by --seed, consumed in call order. Keep
Docs.sample and Docs.top on the main thread in a fixed order (not inside Context.map),
and the same code, arguments and metadata give the same recipe.
"""

import argparse
import dataclasses
import functools
import hashlib
import inspect
import itertools
import json
import math
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
import pyarrow.fs
from lance import LanceDataset
from transformers import PreTrainedTokenizerFast

from ..tokenizer import (
    load_tokenizer,
    open_dataset,
    open_filesystem,
    shuffled_fragment_ids,
)
from ..transfer import LANCE_DATA_DIRECTORY
from .cache import cache_path
from .lengths import Calibration, calibrate, estimate_tokens
from .metadata import DEFAULT_ROOT, Column
from .recipe import (
    RECIPE_FILE,
    RECIPE_VERSION,
    Cursor,
    FragmentSelection,
    Phase,
    Recipe,
    load_recipe,
    read_selection,
    recipe_sha256,
    selection_path,
    write_recipe,
)

DEFAULT_WORKERS = 16
DEFAULT_TOKENIZER = "meta-llama/Llama-3.2-1B"
# prepare.py's, so fragment prefixes match the scored ones
FRAGMENT_SEED = 42
LENGTH_KIND = "text_length"
# LAB.md: repeated tokens may be at most this fraction of the unique ones
MAX_REPEAT_FRACTION = 0.1

type Selection = numpy.ndarray[tuple[int], numpy.dtype[numpy.uint32]]
type Lengths = numpy.ndarray[tuple[int], numpy.dtype[numpy.int64]]


def take_by_priority(
    priorities: Mapping[int, numpy.ndarray],
    lengths: Mapping[int, Lengths],
    token_budget: int,
    random_generator: numpy.random.Generator,
    eligible: Mapping[int, Selection],
    exceed: bool = True,
) -> dict[int, Selection]:
    """
    Documents in descending priority until token_budget, as per-fragment selections.
    Ties break at random, so a coarse score like int_score still takes a uniform sample
    of its boundary class instead of whichever fragments come first. A constant priority
    is a uniform random sample of token_budget tokens.

    eligible are the candidates. exceed takes the smallest prefix that reaches the
    budget; without it, the largest that stays within it, for budgets that are a hard
    limit like the repeat allowance.

    Always one global ranking: a top-k per fragment would tie the threshold to a
    fragment's contents
    """
    keys = list(eligible)
    candidates = [eligible[key].astype(numpy.int64) for key in keys]
    fragment_of = numpy.concatenate(
        [numpy.full(rows.size, index) for index, rows in enumerate(candidates)]
        or [numpy.empty(0, numpy.int64)]
    )
    row_of = numpy.concatenate(candidates or [numpy.empty(0, numpy.int64)])
    all_priorities = numpy.concatenate(
        [priorities[key][rows] for key, rows in zip(keys, candidates, strict=True)]
        or [numpy.empty(0)]
    )
    all_lengths = numpy.concatenate(
        [lengths[key][rows] for key, rows in zip(keys, candidates, strict=True)]
        or [numpy.empty(0, numpy.int64)]
    )

    tiebreak = random_generator.random(all_priorities.size)
    # lexsort sorts by the last key first: priority descending, then the random tiebreak
    order = numpy.lexsort((tiebreak, -all_priorities))
    cumulative = numpy.cumsum(all_lengths[order])

    if exceed:
        if cumulative.size == 0 or cumulative[-1] < token_budget:
            available = int(cumulative[-1]) if cumulative.size else 0
            raise ValueError(
                f"need {token_budget} tokens but only {available} are available"
            )

        # Smallest prefix that reaches the budget
        keep = order[: int(numpy.searchsorted(cumulative, token_budget)) + 1]
    else:
        # Largest prefix that stays within it
        keep = order[: int(numpy.searchsorted(cumulative, token_budget, side="right"))]

    # Group the kept documents by fragment, each fragment's in ascending order
    kept_fragments = fragment_of[keep]
    kept_rows = row_of[keep]
    grouped = numpy.lexsort((kept_rows, kept_fragments))
    counts = numpy.bincount(kept_fragments, minlength=len(keys))
    parts = numpy.split(kept_rows[grouped], numpy.cumsum(counts)[:-1])

    return {
        key: rows.astype(numpy.uint32)
        for key, rows in zip(keys, parts, strict=True)
        if rows.size
    }


def sorted_difference(rows: Selection, removed: Selection | None) -> Selection:
    """
    The rows not in removed, both sorted and unique (as every selection is): what
    numpy.setdiff1d returns, by a binary search per row instead of sorting both again
    """
    if removed is None or removed.size == 0 or rows.size == 0:
        return rows

    at = numpy.searchsorted(removed, rows)
    found = removed[numpy.minimum(at, removed.size - 1)] == rows
    return rows[~found].astype(numpy.uint32)


@dataclass(eq=False)
class Source:
    """
    One Lance dataset, opened under the name the recipe calls it: the fragments its
    text_length covers, each one's estimated tokens per physical row (0 for rows that
    are not documents). Other columns are read on first use (or on open, if asked
    for), then kept
    """

    name: str
    dataset: str
    version: int
    fragment_ids: list[int]
    lengths: dict[int, Lengths]
    calibration: Calibration
    context: Context
    columns: dict[str, dict[int, numpy.ndarray]] = dataclasses.field(
        default_factory=dict
    )

    @functools.cached_property
    def tokens(self) -> int:
        return sum(int(lengths.sum()) for lengths in self.lengths.values())

    @functools.cached_property
    def documents(self) -> int:
        return sum(int(numpy.count_nonzero(x)) for x in self.lengths.values())

    def column(self, kind: str) -> dict[int, numpy.ndarray]:
        """
        The metadata column of kind for every fragment, e.g. a quality score or the
        Paloma match count. Indexed by physical row, like lengths
        """
        if kind not in self.columns:
            column = Column(self.context.meta, self.dataset, kind)
            info = column.info()

            if info is None:
                raise FileNotFoundError(
                    f"{column.uri}: no column; run the {kind} scorer on {self.dataset}"
                )

            if info.get("dataset_version") != self.version:
                raise ValueError(
                    f"{column.uri} is of version {info.get('dataset_version')}, "
                    f"{LENGTH_KIND} of version {self.version}"
                )

            missing = column.missing(self.fragment_ids, self.context.workers)

            if missing:
                raise FileNotFoundError(
                    f"{column.uri} lacks {len(missing)} of the {len(self.fragment_ids)} "
                    f"fragments {LENGTH_KIND} covers (e.g. {missing[:5]}); score it "
                    f"with --fragments {len(self.fragment_ids)}"
                )

            values = column.read_fragments(self.fragment_ids, self.context.workers)

            for fragment_id, fragment_values in values.items():
                if fragment_values.shape != self.lengths[fragment_id].shape:
                    raise ValueError(
                        f"{column.uri}/{fragment_id}.npy has shape "
                        f"{fragment_values.shape}, {LENGTH_KIND} "
                        f"{self.lengths[fragment_id].shape}"
                    )

            self.columns[kind] = values

        return self.columns[kind]

    def all(self) -> Docs:
        return Docs(
            self,
            {
                fragment_id: numpy.flatnonzero(lengths).astype(numpy.uint32)
                for fragment_id, lengths in self.lengths.items()
                if numpy.any(lengths)
            },
        )

    def where(
        self, kind: str, predicate: Callable[[numpy.ndarray], numpy.ndarray]
    ) -> Docs:
        """
        The documents whose kind value passes predicate, a vectorized test that maps a
        fragment's column to a boolean mask, e.g. lambda score: score >= 3. Rows that
        are not documents never pass, whatever their (fill) value
        """
        selections: dict[int, Selection] = {}

        for fragment_id, values in self.column(kind).items():
            mask = numpy.asarray(predicate(values))

            if mask.dtype != numpy.bool_ or mask.shape != values.shape:
                raise ValueError(
                    f"predicate on {kind} must return a boolean mask of shape "
                    f"{values.shape}, not {mask.dtype} {mask.shape}"
                )

            rows = numpy.flatnonzero(mask & (self.lengths[fragment_id] > 0))

            if rows.size:
                selections[fragment_id] = rows.astype(numpy.uint32)

        return Docs(self, selections)


@dataclass(frozen=True, eq=False)
class Docs:
    """
    A selection of one source's documents: per fragment, sorted unique physical rows,
    the form a recipe cursor takes. Immutable, so a rule can keep intermediate
    selections around and combine them with &, | and -
    """

    source: Source
    selections: Mapping[int, Selection]

    @functools.cached_property
    def tokens(self) -> int:
        return sum(
            int(self.source.lengths[fragment_id][rows].sum())
            for fragment_id, rows in self.selections.items()
        )

    @functools.cached_property
    def documents(self) -> int:
        return sum(rows.size for rows in self.selections.values())

    def __and__(self, other: Docs) -> Docs:
        self._check_source(other)
        selections = {}

        for fragment_id, rows in self.selections.items():
            if fragment_id in other.selections:
                both = numpy.intersect1d(
                    rows, other.selections[fragment_id], assume_unique=True
                )

                if both.size:
                    selections[fragment_id] = both.astype(numpy.uint32)

        return Docs(self.source, selections)

    def __or__(self, other: Docs) -> Docs:
        self._check_source(other)
        selections = dict(self.selections)

        for fragment_id, rows in other.selections.items():
            if fragment_id in selections:
                rows = numpy.union1d(selections[fragment_id], rows)

            selections[fragment_id] = rows.astype(numpy.uint32)

        return Docs(self.source, selections)

    def __sub__(self, other: Docs) -> Docs:
        self._check_source(other)
        selections: dict[int, Selection] = {}

        for fragment_id, rows in self.selections.items():
            if fragment_id in other.selections:
                rows = sorted_difference(rows, other.selections[fragment_id])

            if rows.size:
                selections[fragment_id] = rows

        return Docs(self.source, selections)

    def sample(self, tokens: int, exceed: bool = True) -> Docs:
        """
        A uniform random sample worth tokens tokens. exceed takes the smallest sample
        that reaches it; without it, the largest that stays within it (for hard limits
        like the repeat allowance)
        """
        priorities = {
            fragment_id: numpy.zeros(lengths.size)
            for fragment_id, lengths in self.source.lengths.items()
        }
        return self._take(priorities, tokens, exceed)

    def top(self, tokens: int, by: str, exceed: bool = True) -> Docs:
        """
        The highest-scored documents by the column by worth tokens tokens, ties broken
        at random. One global ranking across fragments, never a top-k per fragment.
        NaN ranks last
        """
        priorities = {
            fragment_id: numpy.nan_to_num(column.astype(numpy.float64), nan=-numpy.inf)
            for fragment_id, column in self.source.column(by).items()
        }
        return self._take(priorities, tokens, exceed)

    def _take(
        self, priorities: dict[int, numpy.ndarray], tokens: int, exceed: bool
    ) -> Docs:
        try:
            selections = take_by_priority(
                priorities,
                self.source.lengths,
                tokens,
                self.source.context.random_generator,
                eligible=self.selections,
                exceed=exceed,
            )
        except ValueError as error:
            raise ValueError(f"source {self.source.name}: {error}") from error

        return Docs(self.source, selections)

    def _check_source(self, other: Docs) -> None:
        if other.source is not self.source:
            raise ValueError(
                f"can't combine documents of {self.source.name} and {other.source.name}"
            )


@dataclass
class _PendingCursor:
    phase: str
    name: str
    documents: Docs
    repeat: bool


class Context:
    """
    What a compiler builds the recipe through: opened sources, token budgets, phases
    and cursors. The arguments are on context.arguments, the compiler's own included
    """

    def __init__(self, arguments: argparse.Namespace) -> None:
        self.arguments = arguments
        self.seed: int = arguments.seed
        self.total_tokens: int | None = arguments.total_tokens
        self.margin: float = arguments.margin
        self.workers: int = arguments.workers
        self.meta: str = arguments.meta
        # Local copies of the sources' Lance datasets (src.recipe.cache), or None
        dataset_cache: str | None = getattr(arguments, "dataset_cache", None)
        self.dataset_cache: Path | None = Path(dataset_cache) if dataset_cache else None
        self.tokenizer_name: str = arguments.tokenizer
        self.random_generator = numpy.random.default_rng(self.seed)
        self.sources: dict[str, Source] = {}
        self.phases: list[str] = []
        self.cursors: list[_PendingCursor] = []
        # Extra keys for recipe.json's compiler record, e.g. the recipes it avoids
        self.record: dict[str, Any] = {}

    @functools.cached_property
    def tokenizer(self) -> PreTrainedTokenizerFast:
        return load_tokenizer(self.tokenizer_name)

    @property
    def target(self) -> float:
        """
        total_tokens plus the margin: what a recipe for --total-tokens should hold, so
        no rank runs out a little before the end, estimates' error included
        """
        if self.total_tokens is None:
            raise ValueError("this compiler needs --total-tokens")

        return self.total_tokens * (1 + self.margin)

    def budget(self, fraction: float = 1.0) -> int:
        """
        A fraction of the target, rounded up
        """
        return math.ceil(self.target * fraction)

    def split(
        self, weights: Mapping[str, float], tokens: float | None = None
    ) -> dict[str, int]:
        """
        tokens (default: the target) in proportion to weights, each share rounded up so
        the shares add up to at least tokens. Weights are normalized, so any unit works
        """
        for name, weight in weights.items():
            # Also rejects NaN, which fails every comparison
            if not weight > 0:
                raise ValueError(f"{name} needs a positive weight, not {weight}")

        tokens = self.target if tokens is None else tokens
        total_weight = sum(weights.values())
        return {
            name: math.ceil(tokens * weight / total_weight)
            for name, weight in weights.items()
        }

    def open(self, name: str, dataset: str, columns: Iterable[str] = ()) -> Source:
        return self.open_many({name: dataset}, columns)[name]

    def open_many(
        self, datasets: Mapping[str, str], columns: Iterable[str] = ()
    ) -> dict[str, Source]:
        """
        Opens datasets by recipe source name: every dataset at once, each one's columns
        read in parallel, columns asked for in the same pass. Returns them in the order
        given
        """
        columns = list(columns)

        for name in datasets:
            if name in self.sources:
                raise ValueError(f"source {name} is already open")

        # Once, before the threads: loading a tokenizer isn't thread safe
        tokenizer = self.tokenizer

        def load(item: tuple[str, str]) -> Source:
            name, uri = item
            source = self._open_source(name, uri, tokenizer)

            for kind in columns:
                source.column(kind)

            return source

        opened = self.map(load, list(datasets.items()))
        sources = {source.name: source for source in opened}
        self.sources.update(sources)
        return sources

    def _open_source(
        self, name: str, uri: str, tokenizer: PreTrainedTokenizerFast
    ) -> Source:
        lengths_column = Column(self.meta, uri, LENGTH_KIND)
        info = lengths_column.info()

        if info is None:
            raise FileNotFoundError(
                f"{lengths_column.uri}: no column; run src.recipe.scorers.text_length "
                f"on {uri}"
            )

        version = int(info["dataset_version"])  # type: ignore[call-overload]
        dataset = self._open_dataset(uri, version)
        order = shuffled_fragment_ids(dataset, FRAGMENT_SEED)
        missing = set(lengths_column.missing(order, self.workers))
        # The longest prefix of the order that is scored
        fragment_ids = list(itertools.takewhile(lambda i: i not in missing, order))

        if not fragment_ids:
            raise FileNotFoundError(f"{lengths_column.uri} has no fragments")

        if self.dataset_cache is not None:
            check_cached_fragments(dataset, uri, fragment_ids, self.dataset_cache)

        characters = lengths_column.read_fragments(fragment_ids, self.workers)
        calibration = calibrate(dataset, characters, tokenizer, self.seed)
        lengths = {
            fragment_id: estimate_tokens(values, calibration.tokens_per_character)
            for fragment_id, values in characters.items()
        }
        print(
            f"{name}: {uri} @ {version}, {len(fragment_ids)} of {len(order)} fragments, "
            f"{calibration.tokens_per_character:.4f} tokens per character "
            f"(± {calibration.standard_error / calibration.tokens_per_character:.2%}, "
            f"{calibration.documents:,} documents)",
            flush=True,
        )
        return Source(name, uri, version, fragment_ids, lengths, calibration, self)

    def _open_dataset(self, uri: str, version: int) -> LanceDataset:
        """
        The source's dataset, from --dataset-cache if given. A cached copy has the
        source's manifests, so it opens at the same version with the same fragment ids
        and row addresses, and the recipe still names the source's own URI
        """
        if self.dataset_cache is None:
            return open_dataset(uri, version)

        local = cache_path(uri, self.dataset_cache)

        try:
            return open_dataset(local, version)
        except (OSError, ValueError) as error:
            raise FileNotFoundError(
                f"{local} holds no copy of {uri} version {version} ({error}); copy it "
                "with src.recipe.cache, or compile without --dataset-cache"
            ) from error

    def map[T, R](self, function: Callable[[T], R], items: Sequence[T]) -> list[R]:
        """
        function over items on a thread pool, results in order. For reads (S3 releases
        the GIL) and large numpy work; not for sampling, see the module docstring
        """
        if not items:
            return []

        with ThreadPoolExecutor(max_workers=min(self.workers, len(items))) as pool:
            return list(pool.map(function, items))

    def recipe_documents(
        self, uris: Iterable[str]
    ) -> tuple[dict[str, Docs], list[dict[str, Any]]]:
        """
        Every document the recipes at uris select (all phases, cursors and repeats),
        as Docs of the open sources they read, by source name, plus a record of each
        recipe: its URI and recipe_sha256. A compiler subtracts them to select only
        documents no such recipe trains on.

        A URI ending in /* stands for every recipe directly under that prefix. A
        cursor of a dataset no open source reads is skipped (counted in the record);
        one of an open source's dataset at another version is an error, since row
        addresses only hold within one version. Selections are read from
        --dataset-cache when it holds an identical copy of the recipe, else from the
        recipe itself
        """

        def load(uri: str) -> tuple[Recipe, Recipe]:
            recipe = load_recipe(uri)
            return recipe, self._cached_recipe(recipe)

        # Hundreds of recipe.json reads from S3: on the thread pool
        recipes = self.map(load, expand_recipe_uris(uris))
        by_dataset = {source.dataset: source for source in self.sources.values()}
        records: list[dict[str, Any]] = []
        reads: list[tuple[Recipe, Source, FragmentSelection]] = []

        for recipe, readable in recipes:
            skipped = 0

            for phase in recipe.phases:
                for cursor in phase.cursors:
                    source = by_dataset.get(cursor.dataset)

                    if source is None:
                        skipped += cursor.documents
                        continue

                    if cursor.dataset_version != source.version:
                        raise ValueError(
                            f"{recipe.uri} reads {cursor.dataset} at version "
                            f"{cursor.dataset_version}, this compile at "
                            f"{source.version}: its row addresses can't be compared"
                        )

                    reads.extend((readable, source, f) for f in cursor.fragments)

            records.append(
                {
                    "uri": recipe.uri,
                    "recipe_sha256": recipe_sha256(recipe),
                    "documents_of_other_datasets": skipped,
                }
            )

        rows = self.map(lambda read: read_selection(read[0], read[2]), reads)
        merged: dict[tuple[str, int], list[numpy.ndarray]] = {}

        for (_, source, fragment), selection in zip(reads, rows, strict=True):
            merged.setdefault((source.name, fragment.fragment_id), []).append(selection)

        # A sort per fragment over every recipe's rows: on the thread pool (numpy
        # releases the GIL), since 534 recipes hold over a billion rows
        keys = list(merged)
        unions = self.map(
            lambda key: numpy.unique(numpy.concatenate(merged[key])).astype(
                numpy.uint32
            ),
            keys,
        )
        selections: dict[str, dict[int, Selection]] = {}

        for (name, fragment_id), union in zip(keys, unions, strict=True):
            selections.setdefault(name, {})[fragment_id] = union

        documents = {
            name: Docs(self.sources[name], fragments)
            for name, fragments in selections.items()
        }
        return documents, records

    def subtract(self, documents: Docs, other: Docs) -> Docs:
        """
        documents - other, fragment by fragment on the thread pool: the same
        selection, for sources of hundreds of millions of documents
        """
        documents._check_source(other)
        keys = list(documents.selections)
        rows = self.map(
            lambda key: sorted_difference(
                documents.selections[key], other.selections.get(key)
            ),
            keys,
        )
        return Docs(
            documents.source,
            {key: kept for key, kept in zip(keys, rows, strict=True) if kept.size},
        )

    def _cached_recipe(self, recipe: Recipe) -> Recipe:
        """
        recipe, pointed at its copy in --dataset-cache when that copy is identical
        """
        if self.dataset_cache is None:
            return recipe

        local = cache_path(recipe.uri, self.dataset_cache)

        if not (Path(local) / RECIPE_FILE).is_file():
            return recipe

        cached = load_recipe(local)
        return cached if cached.to_dict() == recipe.to_dict() else recipe

    def phase(self, name: str) -> None:
        """
        Starts a phase; phases train in the order they start, and cursor adds to the
        latest one
        """
        if name in self.phases:
            raise ValueError(f"phase {name} already exists")

        self.phases.append(name)

    def cursor(self, name: str, documents: Docs, repeat: bool = False) -> None:
        if not self.phases:
            raise ValueError("start a phase before adding cursors")

        phase = self.phases[-1]

        if any(c.phase == phase and c.name == name for c in self.cursors):
            raise ValueError(f"phase {phase} already has a cursor {name}")

        if not documents.documents:
            raise ValueError(f"cursor {phase}/{name} selects no documents")

        self.cursors.append(_PendingCursor(phase, name, documents, repeat))

    def build(
        self, compiler: Mapping[str, Any]
    ) -> tuple[Recipe, dict[tuple[str, str, int], Selection]]:
        selections: dict[tuple[str, str, int], Selection] = {}
        phases = []

        for phase_name in self.phases:
            cursors = []

            for pending in self.cursors:
                if pending.phase != phase_name:
                    continue

                source = pending.documents.source
                fragments = []

                for fragment_id in sorted(pending.documents.selections):
                    rows = pending.documents.selections[fragment_id]
                    selections[(phase_name, pending.name, fragment_id)] = rows
                    fragments.append(
                        FragmentSelection(
                            fragment_id=fragment_id,
                            selection=selection_path(
                                phase_name, pending.name, fragment_id
                            ),
                            tokens=int(source.lengths[fragment_id][rows].sum()),
                            documents=int(rows.size),
                        )
                    )

                cursors.append(
                    Cursor(
                        name=pending.name,
                        source=source.name,
                        dataset=source.dataset,
                        dataset_version=source.version,
                        repeat=pending.repeat,
                        tokens=sum(f.tokens for f in fragments),
                        documents=sum(f.documents for f in fragments),
                        fragments=fragments,
                    )
                )

            if not cursors:
                raise ValueError(f"phase {phase_name} has no cursors")

            phases.append(
                Phase(
                    name=phase_name,
                    tokens=sum(c.tokens for c in cursors),
                    documents=sum(c.documents for c in cursors),
                    cursors=cursors,
                )
            )

        if not phases:
            raise ValueError("recipe has no phases")

        total_tokens = sum(phase.tokens for phase in phases)
        repeated_tokens = sum(
            c.tokens for phase in phases for c in phase.cursors if c.repeat
        )

        if repeated_tokens > MAX_REPEAT_FRACTION * (total_tokens - repeated_tokens):
            raise ValueError(
                f"{repeated_tokens} repeated tokens exceed {MAX_REPEAT_FRACTION} of the "
                f"{total_tokens - repeated_tokens} counted ones"
            )

        recipe = Recipe(
            version=RECIPE_VERSION,
            seed=self.seed,
            tokenizer=self.tokenizer_name,
            tokens_estimated=True,
            total_tokens=total_tokens,
            repeated_tokens=repeated_tokens,
            phases=phases,
            compiler={
                **compiler,
                **self.record,
                "calibration": {
                    name: source.calibration.to_dict()
                    for name, source in self.sources.items()
                },
            },
        )
        return recipe, selections

    def summary(self) -> str:
        """
        One line per cursor, with how much of its source it keeps
        """
        lines = []

        for cursor in self.cursors:
            source = cursor.documents.source
            kind = "repeat" if cursor.repeat else "unique"
            lines.append(
                f"{cursor.phase}/{cursor.name} ({kind}, {source.name}): "
                f"{cursor.documents.tokens:,} tokens, "
                f"{cursor.documents.tokens / source.tokens:.1%} of {source.dataset}"
            )

        return "\n".join(lines)


def expand_recipe_uris(uris: Iterable[str]) -> list[str]:
    """
    The recipe URIs, each <prefix>/* replaced by every directory directly under
    <prefix> that holds a recipe.json, sorted. Duplicates are dropped
    """
    expanded: list[str] = []

    for uri in uris:
        if not uri.endswith("/*"):
            expanded.append(uri.rstrip("/"))
            continue

        prefix = uri.removesuffix("/*")
        filesystem, root = open_filesystem(prefix)
        children = [
            child
            for child in filesystem.get_file_info(pyarrow.fs.FileSelector(root))
            if child.type == pyarrow.fs.FileType.Directory
        ]
        # A request per child: hundreds under a sweep's prefix, so in parallel
        with ThreadPoolExecutor(max_workers=32) as pool:
            infos = list(
                pool.map(
                    filesystem.get_file_info,
                    [f"{child.path}/{RECIPE_FILE}" for child in children],
                )
            )
        found = sorted(
            f"{prefix}/{child.base_name}"
            for child, info in zip(children, infos, strict=True)
            if info.type == pyarrow.fs.FileType.File
        )

        if not found:
            raise FileNotFoundError(f"{uri}: no recipe under {prefix}")

        expanded.extend(found)

    return list(dict.fromkeys(expanded))


def _git(directory: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        )
    except OSError, subprocess.CalledProcessError:
        return None

    return result.stdout.strip()


def compiler_record(
    compile: Callable[..., object], path: Path, arguments: argparse.Namespace
) -> dict[str, Any]:
    """
    Where the recipe's rules came from. dirty means the working tree had uncommitted
    changes, so the commit alone may not reproduce the recipe; compiler.py still has
    the compiler's own code, though not the harness's. Scorers record their setup the
    same way (see scorers/harness.py)
    """
    module = compile.__module__

    # Under python -m the module is __main__; its spec has the real name
    if module == "__main__":
        spec = getattr(sys.modules["__main__"], "__spec__", None)
        module = spec.name if spec is not None else module

    root = _git(path.parent, "rev-parse", "--show-toplevel")
    status = _git(path.parent, "status", "--porcelain")

    return {
        "module": module,
        "path": str(path.relative_to(root)) if root else str(path),
        "git_commit": _git(path.parent, "rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "argv": sys.argv[1:],
        "arguments": vars(arguments),
    }


def check_cached_fragments(
    dataset: LanceDataset, uri: str, fragment_ids: Iterable[int], cache: Path
) -> None:
    """
    Raises unless the cached dataset holds every data file of the given fragments at
    its manifest's size, rather than letting a read fail halfway through a compile
    (or quietly fall back to S3)
    """
    missing = []

    for fragment_id in fragment_ids:
        fragment = dataset.get_fragment(fragment_id)

        if fragment is None:
            raise ValueError(f"{dataset.uri} has no fragment {fragment_id}")

        for data_file in fragment.metadata.files:
            path = Path(dataset.uri) / LANCE_DATA_DIRECTORY / data_file.path

            if not path.is_file() or path.stat().st_size != data_file.file_size_bytes:
                missing.append(str(path))

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} data files of {uri} are missing from {cache}, e.g. "
            f"{missing[0]}; copy it with src.recipe.cache, or compile without "
            "--dataset-cache"
        )


# run()'s arguments that only choose where the compile logs, not what it selects, so
# recipe.json's compiler record leaves them out
LOGGING_ARGUMENTS = ("run_name", "no_wandb")


def compile_metrics(recipe: Recipe, seconds: float) -> dict[str, float]:
    """
    What a compile logs to Flock: the totals build() put in the recipe, per phase and
    per cursor (phase/cursor), and the wall time
    """
    metrics: dict[str, float] = {
        "compile/total_tokens": recipe.total_tokens,
        "compile/repeated_tokens": recipe.repeated_tokens,
        "compile/documents": sum(phase.documents for phase in recipe.phases),
        "compile/seconds": seconds,
    }

    for phase in recipe.phases:
        metrics[f"compile/phase/{phase.name}/tokens"] = phase.tokens
        metrics[f"compile/phase/{phase.name}/documents"] = phase.documents

        for cursor in phase.cursors:
            key = f"compile/cursor/{phase.name}/{cursor.name}"
            metrics[f"{key}/tokens"] = cursor.tokens
            metrics[f"{key}/documents"] = cursor.documents

    return metrics


def default_run_name(uri: str) -> str:
    """
    prepare-<last component of the recipe URI>-<first 8 hex digits of its sha256>. The
    run name is also the wandb id (with resume allowed, see loggers.py), so outputs
    that share a last component, e.g. .../a/data and .../b/data, need different names
    or the second compile would resume the first's run
    """
    uri = uri.rstrip("/")
    digest = hashlib.sha256(uri.encode()).hexdigest()[:8]
    return f"prepare-{uri.rsplit('/', 1)[-1]}-{digest}"


def log_compile(name: str, config: dict[str, Any], metrics: dict[str, float]) -> None:
    """
    Logs a compile to Flock. The recipe is already written by now, and its --output
    can't be written again, so a tracker failure only warns, with the run as one JSON
    line to log by hand, instead of failing the compile
    """
    # Imported here, not at the top, so the import block stays as it is for the
    # branches that change it
    from ..loggers import WANDB_PROJECT, WandbLogger

    try:
        logger = WandbLogger(WANDB_PROJECT, name, config)
        logger.log(metrics, step=0)
        logger.finish()
    # Whatever the tracker raises (wandb.init raises CommError, among others)
    except Exception as error:  # noqa: BLE001
        # On one line, so the JSON line comes right after it
        reason = " ".join(str(error).split())
        print(
            f"warning: logging to Flock failed ({type(error).__name__}: {reason}); "
            "the recipe is written. The run, to log by hand:",
            flush=True,
        )
        run = {
            "project": WANDB_PROJECT,
            "name": name,
            "config": config,
            "metrics": metrics,
        }
        print(json.dumps(run, default=str), flush=True)


def run(
    compile: Callable[[Context], None],
    add_arguments: Callable[[argparse.ArgumentParser], None] | None = None,
) -> None:
    """
    The entry point of a compiler module: parse arguments, compile, write, summarize.
    The module's docstring is the --help text
    """
    module = sys.modules[compile.__module__]
    parser = argparse.ArgumentParser(
        description=module.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output", required=True, help="recipe directory; never overwritten"
    )
    parser.add_argument(
        "--total-tokens", type=int, help="train.py --total-tokens the recipe is for"
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.01,
        help="extra fraction of tokens, so no rank runs out before --total-tokens "
        "(it also absorbs the error of the estimated lengths)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="threads for parallel reads, per level (sources, then fragments)",
    )
    parser.add_argument("--meta", default=DEFAULT_ROOT, help="metadata root")
    parser.add_argument(
        "--dataset-cache",
        help="read the sources' Lance datasets from this cache (src.recipe.cache) "
        "instead of S3; every scored fragment must be in it",
    )
    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER,
        help="the tokenizer training uses, for the length estimates",
    )
    parser.add_argument(
        "--run-name",
        help="names the Flock run (default: prepare-<last component of --output>-"
        "<first 8 hex digits of the recipe URI's sha256>)",
    )
    parser.add_argument("--no-wandb", action="store_true", help="don't log to Flock")

    if add_arguments is not None:
        add_arguments(parser)

    arguments = parser.parse_args()
    start = time.perf_counter()

    # Read before compiling, so an edit during a long compile can't change the copy
    source_file = inspect.getsourcefile(compile)

    if source_file is None:
        raise ValueError(f"can't find the source of {compile}")

    path = Path(source_file).resolve()
    compiler_source = path.read_text()
    recorded = {
        key: value
        for key, value in vars(arguments).items()
        if key not in LOGGING_ARGUMENTS
    }
    record = compiler_record(compile, path, argparse.Namespace(**recorded))

    context = Context(arguments)
    compile(context)

    recipe, selections = context.build(record)
    recipe = write_recipe(arguments.output, recipe, selections, compiler_source)
    seconds = time.perf_counter() - start
    print(context.summary())

    for phase in recipe.phases:
        print(
            f"phase {phase.name}: {phase.tokens / recipe.total_tokens:.1%} of training"
        )

        for cursor in phase.cursors:
            print(f"  {cursor.name}: {cursor.tokens / recipe.total_tokens:.3%}")

    print(
        f"wrote {recipe.uri}: {recipe.total_tokens:,} estimated tokens, "
        f"{recipe.repeated_tokens:,} repeated"
    )

    if record["git_dirty"]:
        print(
            "warning: uncommitted changes in the working tree; "
            f"git commit {record['git_commit']} may not reproduce this recipe"
        )

    if not arguments.no_wandb:
        log_compile(
            arguments.run_name or default_run_name(recipe.uri),
            {**vars(arguments), "recipe": recipe.uri, "compiler": recipe.compiler},
            compile_metrics(recipe, seconds),
        )
