"""
Converts version 1 and 2 recipes (selections of prepare.py's shards) into version 3
recipes (selections of the Lance rows those shards were tokenized from).

    python -m src.recipe.convert --recipe s3://mix-and-match/recipes/dolma-v1_7-30b

writes s3://mix-and-match/recipes/dolma-v1_7-30b-v3 (--suffix) and logs to wandb as
prepare-dolma-v1_7-30b-v3. --recipe repeats, one wandb run per recipe.

Every shard keeps row_ids.npy, the Lance _rowaddr of each of its documents, so a shard
selection maps to row addresses with one fancy index. The documents are the same, so
are their token counts, which come from offsets.npy and stay exact (tokens_estimated is
false). Only the order they train in changes: version 3 permutes each cursor's rows
itself instead of reading shards that prepare.py shuffled.

Checks, each fatal:
  - every cursor keeps its document and token counts, and no document appears twice
  - recipe.json adds up and the selections match it (recipe.check_recipe)
  - --verify-documents documents per cursor, drawn at random, tokenize from their Lance
    text to exactly the tokens their shard stored. This checks the row addresses, the
    tokenizer version and documents.encode_documents at once

Run on a compute node (scripts/convert-recipe.sbatch). Never overwrites a recipe.
"""

import argparse
import dataclasses
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy

from ..documents import encode_documents, take_texts
from ..loggers import WandbLogger
from ..tokenizer import ShardStore, load_tokenizer, open_dataset
from . import legacy
from .compile import _git
from .legacy_metadata import source_dataset
from .recipe import (
    COMPILER_FILE,
    RECIPE_VERSION,
    TEXT_COLUMN,
    Cursor,
    FragmentSelection,
    Phase,
    Recipe,
    Selection,
    check_recipe,
    selection_path,
    split_row_addresses,
    write_recipe,
)

WANDB_PROJECT = "lab7-data-curation"


@dataclasses.dataclass
class ConvertedCursor:
    cursor: Cursor
    selections: dict[int, Selection]
    # For verification: (shard, index in the shard's stored order, row address)
    samples: list[tuple[str, int, int]]


def convert_cursor(
    recipe_store: ShardStore,
    phase: str,
    cursor: legacy.Cursor,
    datasets: dict[str, tuple[str, int]],
    samples: int,
    random_generator: numpy.random.Generator,
    workers: int,
) -> ConvertedCursor:
    store = ShardStore(cursor.store)
    dataset, version = datasets[cursor.store]

    def read(
        shard: legacy.ShardSelection,
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        selection = recipe_store.read_array(shard.selection).astype(numpy.int64)
        row_ids = store.read_row_ids(shard.name)
        lengths = numpy.diff(store.read_offsets(shard.name))

        if selection.size != shard.documents:
            raise ValueError(
                f"{shard.selection}: {selection.size} documents, recipe.json says "
                f"{shard.documents}"
            )

        if int(lengths[selection].sum()) != shard.tokens:
            raise ValueError(
                f"{shard.selection}: {int(lengths[selection].sum())} tokens, "
                f"recipe.json says {shard.tokens}"
            )

        return row_ids[selection], lengths[selection], selection

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(read, cursor.shards))

    addresses = numpy.concatenate([part[0] for part in parts]).astype(numpy.uint64)
    lengths = numpy.concatenate([part[1] for part in parts])
    fragment_ids, rows = split_row_addresses(addresses)

    order = numpy.lexsort((rows, fragment_ids))
    fragment_ids, rows, lengths = fragment_ids[order], rows[order], lengths[order]
    duplicate = (fragment_ids[1:] == fragment_ids[:-1]) & (rows[1:] == rows[:-1])

    if duplicate.any():
        raise ValueError(f"cursor {phase}/{cursor.name} selects a row twice")

    starts = numpy.flatnonzero(numpy.r_[True, fragment_ids[1:] != fragment_ids[:-1]])
    stops = numpy.r_[starts[1:], fragment_ids.size]
    selections: dict[int, Selection] = {}
    fragments: list[FragmentSelection] = []

    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        fragment_id = int(fragment_ids[start])
        selections[fragment_id] = rows[start:stop]
        fragments.append(
            FragmentSelection(
                fragment_id=fragment_id,
                selection=selection_path(phase, cursor.name, fragment_id),
                tokens=int(lengths[start:stop].sum()),
                documents=stop - start,
            )
        )

    converted = Cursor(
        name=cursor.name,
        source=cursor.source,
        dataset=dataset,
        dataset_version=version,
        repeat=cursor.repeat,
        tokens=sum(fragment.tokens for fragment in fragments),
        documents=sum(fragment.documents for fragment in fragments),
        fragments=fragments,
        text_column=TEXT_COLUMN,
    )

    if (converted.tokens, converted.documents) != (cursor.tokens, cursor.documents):
        raise ValueError(
            f"cursor {phase}/{cursor.name}: {converted.documents} documents and "
            f"{converted.tokens} tokens, the old recipe has {cursor.documents} and "
            f"{cursor.tokens}"
        )

    # Samples drawn from the old selection, by position in the cursor's documents
    shard_bounds = numpy.cumsum([0] + [shard.documents for shard in cursor.shards])
    picks = random_generator.choice(
        cursor.documents, size=min(samples, cursor.documents), replace=False
    )
    chosen: list[tuple[str, int, int]] = []

    for pick in numpy.sort(picks).tolist():
        index = int(numpy.searchsorted(shard_bounds, pick, side="right")) - 1
        shard = cursor.shards[index]
        position = pick - int(shard_bounds[index])
        document = int(parts[index][2][position])
        address = int(parts[index][0][position])
        chosen.append((shard.name, document, address))

    return ConvertedCursor(converted, selections, chosen)


def verify_documents(
    converted: ConvertedCursor, store_uri: str, tokenizer_name: str, workers: int
) -> int:
    """
    Tokenizes every sampled document from Lance and compares with its shard's tokens.
    Returns how many were checked
    """
    if not converted.samples:
        return 0

    store = ShardStore(store_uri)
    cursor = converted.cursor
    dataset = open_dataset(cursor.dataset, cursor.dataset_version)
    tokenizer = load_tokenizer(tokenizer_name)

    def stored(sample: tuple[str, int, int]) -> numpy.ndarray:
        shard, document, _ = sample
        start, stop = store.read_offsets_slice(shard, document, document + 2)
        return store.read_tokens_slice(shard, int(start), int(stop))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        expected = list(pool.map(stored, converted.samples))

    addresses = numpy.array([sample[2] for sample in converted.samples], numpy.uint64)
    texts = take_texts(dataset, addresses, cursor.text_column)

    if any(not text for text in texts):
        raise ValueError(f"cursor {cursor.name}: a selected row has no text")

    encoded = encode_documents(tokenizer, [text for text in texts if text])

    for sample, want, got in zip(converted.samples, expected, encoded, strict=True):
        if not numpy.array_equal(want, got):
            raise ValueError(
                f"cursor {cursor.name}: document {sample[1]} of shard {sample[0]} "
                f"(row address {sample[2]}) tokenizes to {got.size} tokens that differ "
                f"from the {want.size} its shard stored"
            )

    return len(converted.samples)


def convert(
    uri: str, output: str, samples: int, workers: int
) -> tuple[Recipe, dict[str, float]]:
    start = time.perf_counter()
    old = legacy.load_recipe(uri)
    recipe_store = ShardStore(old.uri)
    random_generator = numpy.random.default_rng(old.seed)

    stores = sorted({c.store for phase in old.phases for c in phase.cursors})
    datasets = {store: source_dataset(ShardStore(store)) for store in stores}

    for store in stores:
        metadata = ShardStore(store).read_json("metadata.json")
        assert metadata is not None

        if metadata["tokenizer"] != old.tokenizer:
            raise ValueError(
                f"{store} was tokenized with {metadata['tokenizer']}, the recipe says "
                f"{old.tokenizer}"
            )

    phases: list[Phase] = []
    selections: dict[tuple[str, str, int], Selection] = {}
    checked = 0

    for phase in old.phases:
        cursors: list[Cursor] = []

        for cursor in phase.cursors:
            converted = convert_cursor(
                recipe_store,
                phase.name,
                cursor,
                datasets,
                samples,
                random_generator,
                workers,
            )
            checked += verify_documents(converted, cursor.store, old.tokenizer, workers)
            cursors.append(converted.cursor)

            for fragment_id, rows in converted.selections.items():
                selections[(phase.name, cursor.name, fragment_id)] = rows

            print(
                f"convert: {phase.name}/{cursor.name}: {converted.cursor.documents:,} "
                f"documents, {converted.cursor.tokens:,} tokens, "
                f"{len(converted.cursor.fragments)} fragments of "
                f"{converted.cursor.dataset} @ {converted.cursor.dataset_version}, "
                f"{len(converted.samples)} verified",
                flush=True,
            )

        phases.append(
            Phase(
                name=phase.name,
                tokens=sum(cursor.tokens for cursor in cursors),
                documents=sum(cursor.documents for cursor in cursors),
                cursors=cursors,
            )
        )

    path = Path(__file__)
    status = _git(path.parent, "status", "--porcelain")
    recipe = Recipe(
        version=RECIPE_VERSION,
        seed=old.seed,
        tokenizer=old.tokenizer,
        tokens_estimated=False,
        total_tokens=sum(phase.tokens for phase in phases),
        repeated_tokens=sum(
            c.tokens for phase in phases for c in phase.cursors if c.repeat
        ),
        phases=phases,
        compiler={
            "module": "src.recipe.convert",
            "git_commit": _git(path.parent, "rev-parse", "HEAD"),
            "git_dirty": None if status is None else bool(status),
            "argv": sys.argv[1:],
            "converted_from": old.uri,
            "converted_from_version": old.version,
            # The compiler that selected the documents, as the old recipe recorded it
            "original_compiler": old.compiler,
        },
    )

    if (recipe.total_tokens, recipe.repeated_tokens) != (
        old.total_tokens,
        old.repeated_tokens,
    ):
        raise ValueError(
            f"{uri}: {recipe.total_tokens} tokens ({recipe.repeated_tokens} repeated) "
            f"after converting, {old.total_tokens} ({old.repeated_tokens}) before"
        )

    check_recipe(recipe, selections)
    # The rules that chose these documents are the old compiler's, so keep its code
    compiler_source = None
    if recipe_store.has_array(COMPILER_FILE):
        with recipe_store.filesystem.open_input_stream(
            str(recipe_store.root / COMPILER_FILE)
        ) as stream:
            compiler_source = stream.read().decode()

    written = write_recipe(output, recipe, selections, compiler_source)
    stats = {
        "convert/documents": sum(phase.documents for phase in phases),
        "convert/tokens": recipe.total_tokens,
        "convert/repeated_tokens": recipe.repeated_tokens,
        "convert/fragments": len(selections),
        "convert/verified_documents": checked,
        "convert/seconds": time.perf_counter() - start,
    }
    return written, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recipe", action="append", required=True)
    parser.add_argument("--suffix", default="-v3", help="output is <recipe><suffix>")
    parser.add_argument(
        "--output-dir",
        help="write <output-dir>/<recipe name><suffix> instead, e.g. a local directory "
        "for a trial conversion",
    )
    parser.add_argument("--verify-documents", type=int, default=64)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--no-wandb", action="store_true", help="log to console only")
    arguments = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    for uri in arguments.recipe:
        output = uri.rstrip("/") + arguments.suffix

        if arguments.output_dir is not None:
            name = output.rsplit("/", 1)[-1]
            output = f"{arguments.output_dir.rstrip('/')}/{name}"
        run_name = f"prepare-{output.rstrip('/').rsplit('/', 1)[-1]}"
        recipe, stats = convert(
            uri, output, arguments.verify_documents, arguments.workers
        )
        print(
            f"convert: {uri} -> {recipe.uri}: {stats['convert/documents']:,} "
            f"documents, {recipe.total_tokens:,} tokens, "
            f"{stats['convert/verified_documents']} verified, "
            f"{stats['convert/seconds']:.0f} s",
            flush=True,
        )

        if not arguments.no_wandb:
            logger = WandbLogger(
                WANDB_PROJECT,
                run_name,
                {**vars(arguments), "recipe": uri, "output": recipe.uri},
            )
            logger.log(stats, step=0)
            logger.finish()


if __name__ == "__main__":
    main()
