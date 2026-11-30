"""
The harness scorers run in. A scorer is a module in src/recipe/scorers/ that writes one
per-document metadata column of a Lance dataset (src/recipe/metadata.py): one value per
row, one file per fragment. The module holds what is particular to the scorer; this
module handles the rest:

    from .harness import Context, TextScorer, run

    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--model", required=True)

    def fetch(context: Context) -> None:       # optional: extra downloads for process
        hf_hub_download(...)

    def setup(context: Context) -> TextScorer:
        return TextScorer(
            info={"scorer": "fasttext", "model": context.arguments.model},
            build=functools.partial(build, context.arguments.model),
        )

    if __name__ == "__main__":
        run(setup, add_arguments, fetch=fetch, kind="fasttext")

setup returns one of:
  - TextScorer: scores each row's text. build is called once per worker process and
    returns the scoring function; it must pickle, since workers are spawned
  - ColumnScorer: reads columns of the Lance dataset and turns them into one value per
    row with a vectorized transform, on the main process

run() parses the common arguments plus the scorer's own from add_arguments:

    --dataset            the Lance dataset, by its canonical URI (s3://...)
    --dataset-version    the version to score; default the column's (info.json), else
                         the mirror's, else the latest
    --fragments K|all    the first K fragments in prepare.py's shuffled order (--seed)
    --meta               the meta root, default s3://mix-and-match/meta
    --kind, --workers, --fetch-workers, --run-name, --no-wandb, --part,
    --merge-parts, --stage, --mirror, --remote

and then by --stage:

    fetch     mirrors the fragments, then calls fetch
    process   calls setup, scans the fragments the column still lacks (from --mirror)
    / all     in parallel, writes one <fragment_id>.npy each, and logs progress and a
              summary of the column over every --fragments fragment to wandb
    upload    copies the local column (--meta) to the same place under --remote

Next to the fragments, like a compiler beside its recipe:

    info.json              the scorer's settings and the dataset version; a run with
                           other settings or another version is refused, so a new
                           scorer or new settings need a new kind
    records/<run>.json     where each run's fragments came from: git commit, dirty,
                           argv, arguments, and the fragments it wrote. Recorded only,
                           never compared
    records/<run>.py       a copy of the scorer module's code then

Fragments are skipped by name, so rerunning, or rerunning with a larger --fragments,
only scores what is missing. A run that finds every fragment there changes nothing
and opens no wandb run.

A slow scorer (a fastText model over tens of millions of documents) can be split over
several nodes: N jobs with --part 0/N ... --part N-1/N each score every N-th of the
--fragments fragments and write their files directly (logging to the console only).
Then one job with --merge-parts N checks that every fragment is there and logs the
column's summary to wandb. Every part must use the same scorer settings (info.json is
checked by each).
"""

import argparse
import inspect
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy
from lance import LanceDataset

from ...documents import limit_lance_threads
from ...loggers import WANDB_PROJECT, ConsoleLogger, WandbLogger
from ...mirror import (
    check_mirrored,
    fetch_fragments,
    open_mirror,
    open_mirrored_dataset,
)
from ...stages import add_stage_arguments, check_stage, upload_store
from ...tokenizer import open_dataset
from ..compile import compiler_record
from ..metadata import (
    DEFAULT_ROOT,
    Column,
    column_uri,
    physical_rows,
    retry,
    scan_columns,
    scored_fragment_ids,
    split_by_fragment,
)
from .text import ScorerFactory, scan_texts

# prepare.py's default, so --fragments K takes the fragments its stores did
DEFAULT_SEED = 42
# Fragments scanned and written at a time, and how often a failed batch is retried
BATCH_FRAGMENTS = 4
BATCH_RETRIES = 3
# Files --stage fetch downloads at once. On a Forerunner1 login node one fetch went
# from ~77 MB/s with 8 at once to ~470 MB/s with 64, but the total over all fetches
# stayed around 350-470 MB/s: 4 fetches of 32 reached it, while 6 of 64 made Flock
# time out (curl "Operation too slow")
DEFAULT_FETCH_WORKERS = 32

type Logger = ConsoleLogger | WandbLogger


@dataclass
class TextScorer:
    """
    Scores the text of every row: each worker process calls build() once, then scores
    batches of batch_size texts with what it returns, one value per text
    """

    info: Mapping[str, object]
    build: ScorerFactory
    batch_size: int = 1024


@dataclass
class ColumnScorer:
    """
    Reads columns of the dataset; transform maps them, as one array per column over
    every scanned row, to one value per row
    """

    info: Mapping[str, object]
    columns: list[str]
    transform: Callable[[dict[str, numpy.ndarray]], numpy.ndarray]


type Scorer = TextScorer | ColumnScorer


@dataclass
class Context:
    arguments: argparse.Namespace
    column: Column
    # The canonical URI (dataset.uri is the mirror's path when reading a mirror)
    dataset_uri: str
    dataset: LanceDataset
    # Every fragment --fragments names, in shuffled order
    fragment_ids: list[int]
    workers: int
    mirror: str | None
    # Kept until run() returns, e.g. for files the workers memory-map
    scratch: Path

    @property
    def kind(self) -> str:
        return self.column.kind


class Progress:
    """
    Called once per scanned fragment, in fragment order, with its row count
    """

    def __init__(self, logger: Logger, fragments: int) -> None:
        self.logger = logger
        self.fragments = fragments
        self.done = 0
        self.rows = 0
        self.start_time = time.monotonic()

    def __call__(self, rows: int) -> None:
        self.done += 1
        self.rows += rows
        self.logger.log(
            {
                "score/fragments": self.done,
                "score/fragment_fraction": self.done / self.fragments,
                "score/rows": self.rows,
                "score/rows_per_second": self.rows
                / (time.monotonic() - self.start_time),
            },
            step=self.done,
        )


def open_logger(name: str | None, config: Mapping[str, object]) -> Logger:
    if name is None:
        return ConsoleLogger()

    return WandbLogger(WANDB_PROJECT, name, dict(config))


def column_summary(values: numpy.ndarray) -> dict[str, float]:
    """
    Distribution of a column over every row. Non-numeric columns only get their row
    count
    """
    summary: dict[str, float] = {"score/documents": values.size}

    numeric = values.dtype == numpy.bool_ or numpy.issubdtype(
        values.dtype, numpy.number
    )

    if not numeric or values.size == 0:
        return summary

    floats = values.astype(numpy.float64)
    finite = floats[numpy.isfinite(floats)]
    summary["score/nan_fraction"] = 1 - finite.size / floats.size

    if finite.size:
        summary["score/mean"] = float(finite.mean())
        summary["score/std"] = float(finite.std())
        summary["score/min"] = float(finite.min())
        summary["score/max"] = float(finite.max())
        # For Paloma, the fraction of contaminated documents
        summary["score/nonzero_fraction"] = (
            float(numpy.count_nonzero(finite)) / floats.size
        )

    return summary


def finish(
    logger: Logger, column: Column, fragment_ids: list[int], seconds: float
) -> None:
    """
    Summarizes the column over every --fragments fragment, i.e. every physical row of
    them, the fill of rows without a value included (NaN for floats, so not in the
    mean; 0 otherwise)
    """
    values = numpy.concatenate(list(column.read_fragments(fragment_ids).values()))
    summary = {**column_summary(values), "score/seconds": seconds}
    print(
        f"{column.uri}: "
        + " ".join(
            f"{key.removeprefix('score/')}={value:.6g}"
            for key, value in summary.items()
        ),
        flush=True,
    )

    if not isinstance(logger, WandbLogger):
        return

    for key, value in summary.items():
        logger.run.summary[key] = value

    if "score/mean" in summary:
        floats = values.astype(numpy.float64)
        logger.run.summary["score/histogram"] = logger.wandb.Histogram(
            floats[numpy.isfinite(floats)]
        )

    logger.finish()


def parse_part(value: str) -> tuple[int, int]:
    """
    --part I/N: this job's index and the number of parts
    """
    index, _, parts = value.partition("/")

    try:
        part = int(index), int(parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected I/N, not {value!r}") from None

    if not 0 <= part[0] < part[1]:
        raise argparse.ArgumentTypeError(f"need 0 <= I < N, not {value!r}")

    return part


def parse_fragments(value: str) -> int | None:
    """
    --fragments K or all (None)
    """
    if value == "all":
        return None

    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a count or all, not {value!r}"
        ) from None

    if count <= 0:
        raise argparse.ArgumentTypeError(f"need a positive count, not {value!r}")

    return count


def score(
    context: Context,
    scorer: Scorer,
    record: Mapping[str, object],
    scorer_source: str,
    run_name: str,
    log_to_wandb: bool,
) -> None:
    column, workers = context.column, context.workers
    part: tuple[int, int] | None = context.arguments.part
    merge: int | None = context.arguments.merge_parts
    info = {
        **scorer.info,
        "dataset": context.dataset_uri,
        "dataset_version": context.dataset.version,
    }
    column.ensure_info(info)
    config = {**vars(context.arguments), **info, "kind": column.kind}

    if merge is not None:
        missing = column.missing(context.fragment_ids, workers)

        if missing:
            raise FileNotFoundError(
                f"{column.uri} lacks {len(missing)} of {len(context.fragment_ids)} "
                f"fragments (e.g. {missing[:5]}); run the {merge} parts first"
            )

        logger = open_logger(run_name if log_to_wandb else None, config)
        finish(logger, column, context.fragment_ids, 0.0)
        return

    targets = context.fragment_ids

    if part is not None:
        index, parts = part

        if parts > len(targets):
            raise ValueError(f"{len(targets)} fragments, fewer than {parts} parts")

        targets = targets[index::parts]

    todo = column.missing(targets, workers)

    if not todo:
        print(f"{column.uri} already has all {len(targets)} fragments", flush=True)
        return

    print(
        f"{column.uri}: scoring {len(todo)} of {len(targets)} fragments "
        f"({len(targets) - len(todo)} already there)",
        flush=True,
    )
    logger: Logger = (
        ConsoleLogger()
        if part is not None
        else open_logger(run_name if log_to_wandb else None, config)
    )
    progress = Progress(logger, len(todo))

    def score_batch(batch: list[int]) -> None:
        if isinstance(scorer, TextScorer):
            addresses, values = scan_texts(
                context.dataset,
                batch,
                scorer.build,
                scorer.batch_size,
                workers,
                progress,
            )
        else:
            addresses, columns = scan_columns(
                context.dataset, batch, scorer.columns, workers, progress
            )
            values = numpy.asarray(scorer.transform(columns))

            if values.shape != addresses.shape:
                raise ValueError(
                    f"transform returned shape {values.shape} for {addresses.size} rows"
                )

        rows = physical_rows(context.dataset, batch)
        by_fragment = split_by_fragment(addresses, values, rows)

        with ThreadPoolExecutor(max_workers=min(workers, 32)) as pool:
            list(
                pool.map(
                    lambda item: column.write_fragment(item[0], item[1], rows[item[0]]),
                    by_fragment.items(),
                )
            )

    # A few fragments at a time, each batch written before the next is scanned, so an
    # S3 error (Flock drops requests under load) costs one batch, retried, not the run
    for start in range(0, len(todo), BATCH_FRAGMENTS):
        batch = todo[start : start + BATCH_FRAGMENTS]
        done = progress.done
        rows_done = progress.rows

        def attempt(
            batch: list[int] = batch, done: int = done, rows_done: int = rows_done
        ) -> None:
            # A retried batch counts its fragments once
            progress.done, progress.rows = done, rows_done
            score_batch(batch)

        retry(attempt, f"{column.uri} fragments {batch}", retries=BATCH_RETRIES)

    # After the fragments, so a record only names fragments that are there
    column.write_record(run_name, {**record, "fragments": todo}, scorer_source)
    print(f"wrote {len(todo)} fragments of {column.uri}", flush=True)

    if part is None:
        finish(
            logger, column, context.fragment_ids, time.monotonic() - progress.start_time
        )


def open_scored_dataset(arguments: argparse.Namespace, column: Column) -> LanceDataset:
    """
    The dataset at the version to score: --dataset-version, else the column's, else
    the mirror's, else the latest. Read from --mirror except to fetch it
    """
    version: int | None = arguments.dataset_version
    info = column.info()

    if version is None and info is not None:
        version = int(info["dataset_version"])  # type: ignore[call-overload]

    if arguments.mirror is not None and arguments.stage != "fetch":
        mirror = open_mirror(arguments.mirror, arguments.dataset, version)
        return open_mirrored_dataset(arguments.mirror, mirror)

    return open_dataset(arguments.dataset, version)


def run(
    setup: Callable[[Context], Scorer],
    add_arguments: Callable[[argparse.ArgumentParser], None] | None = None,
    fetch: Callable[[Context], None] | None = None,
    kind: str | Callable[[argparse.Namespace], str] | None = None,
) -> None:
    """
    The entry point of a scorer module. kind is the default --kind, or a function of
    the arguments for one (e.g. the column a scorer copies); None makes --kind
    required. The module's docstring is the --help text
    """
    module = sys.modules[setup.__module__]
    parser = argparse.ArgumentParser(
        description=module.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset", required=True, help="Lance dataset, by its canonical URI"
    )
    parser.add_argument(
        "--dataset-version",
        type=int,
        help="default: the column's, else the mirror's, else the latest",
    )
    parser.add_argument(
        "--fragments",
        type=parse_fragments,
        required=True,
        metavar="K|all",
        help="score the first K fragments of the shuffled order (--seed), or all",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="seed of the fragment order (prepare.py's)",
    )
    parser.add_argument(
        "--meta",
        default=DEFAULT_ROOT,
        help="meta root the column goes under; local for the split stages",
    )
    parser.add_argument(
        "--kind",
        default=kind if isinstance(kind, str) else None,
        required=kind is None,
        help="metadata kind to write",
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--fetch-workers",
        type=int,
        default=DEFAULT_FETCH_WORKERS,
        help="files --stage fetch downloads at once (default: %(default)s)",
    )
    parser.add_argument(
        "--run-name",
        required=True,
        help="names the wandb run and the record, e.g. score-<kind>-<dataset>",
    )
    parser.add_argument("--no-wandb", action="store_true", help="log to console only")
    split = parser.add_mutually_exclusive_group()
    split.add_argument(
        "--part",
        type=parse_part,
        metavar="I/N",
        help="score only every N-th of the fragments, starting at I",
    )
    split.add_argument(
        "--merge-parts",
        type=int,
        metavar="N",
        help="check the N parts wrote every fragment and log the column's summary",
    )
    add_stage_arguments(parser)

    if add_arguments is not None:
        add_arguments(parser)

    arguments = parser.parse_args()
    check_stage(arguments, "meta")
    # Before this process opens the dataset (see documents.limit_lance_threads)
    limit_lance_threads(8)
    resolved_kind: str

    # --kind is set (given or defaulted) unless kind is a function
    if arguments.kind is not None:
        resolved_kind = arguments.kind
    elif kind is not None and not isinstance(kind, str):
        resolved_kind = kind(arguments)
    else:
        raise ValueError("no --kind")

    column = Column(arguments.meta, arguments.dataset, resolved_kind)

    if arguments.stage == "upload":
        if column.info() is None:
            raise FileNotFoundError(f"{column.uri} holds no column")

        upload_store(
            column.uri, column_uri(arguments.remote, arguments.dataset, resolved_kind)
        )
        return

    dataset = open_scored_dataset(arguments, column)
    fragment_ids = scored_fragment_ids(dataset, arguments.fragments, arguments.seed)

    with tempfile.TemporaryDirectory() as scratch:
        context = Context(
            arguments,
            column,
            arguments.dataset,
            dataset,
            fragment_ids,
            arguments.workers,
            arguments.mirror,
            Path(scratch),
        )

        if arguments.stage == "fetch":
            fetch_fragments(
                arguments.dataset,
                dataset.version,
                arguments.mirror,
                fragment_ids,
                arguments.fetch_workers,
            )

            if fetch is not None:
                fetch(context)

            return

        if arguments.mirror is not None:
            mirror = open_mirror(arguments.mirror, arguments.dataset, dataset.version)
            check_mirrored(mirror, arguments.mirror, fragment_ids)

        # Read before scoring, so an edit during a long run can't change the copy
        source_file = inspect.getsourcefile(setup)

        if source_file is None:
            raise ValueError(f"can't find the source of {setup}")

        path = Path(source_file).resolve()
        scorer_source = path.read_text()
        record = compiler_record(setup, path, arguments)

        score(
            context,
            setup(context),
            record,
            scorer_source,
            arguments.run_name,
            not arguments.no_wandb,
        )
