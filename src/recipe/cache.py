"""
A local copy of everything a version 3 recipe reads while training, so the ranks read
/work instead of S3. An s3://<bucket>/<key> URI maps to <cache>/<bucket>/<key>:

    <cache>/<bucket>/<recipe key>/recipe.json             the recipe, as on S3
    <cache>/<bucket>/<recipe key>/selections/...          its selection files
    <cache>/<bucket>/<dataset key>/_versions/, ...        every file of each Lance
                                                          dataset outside data/
    <cache>/<bucket>/<dataset key>/data/<file>.lance      the data files of the
                                                          fragments the recipe selects
    <cache>/<bucket>/<meta key>/<dataset key>/<kind>/...  metadata columns (--columns),
                                                          for compiling (--meta)

The manifests are the source's, so the copy opens at the same version with the same
fragment ids and row addresses (like src/mirror.py's mirrors). It still lists the
fragments that were not copied, but the recipe never reads them. One cache holds any
number of recipes, and recipes over the same datasets share their files.

Why: Flock S3 gives about 0.85 GB/s in total however many nodes read, and much less for
the random reads training makes (tens to hundreds of documents per second, against
~100k per second from /work; see src/bench_stream.py). Training reads documents in a
uniformly random order, so it needs every selected fragment from the first step on.

    python -m src.recipe.cache --recipe s3://mix-and-match/recipes/dolma-v1_7-30b-v3 \\
        --cache /work/u9216411/acd115198/recipe-cache

Metadata columns are copied for compiling rather than training: a compile reads every
scored fragment's column of every source, thousands of small files, and spread over a
compile of an hour or more each read is another chance for Flock S3 to fail it. Copied
up front, the S3 risk is confined to the few minutes of the copy, and the compile reads
/work (--meta <cache>/mix-and-match/meta):

    python -m src.recipe.cache --columns text_length paloma_decontamination \\
        --datasets s3://flock-datasets/dolma-v1_7/wiki/train ... \\
        --cache /work/u9216411/acd115198/recipe-cache

Column files never change once written (metadata.py), so a file already there is
current, and a rerun only copies the fragments scored since.

Run it on a compute node (scripts/cache-recipe.sbatch). Every file is written to a
temporary file of its own and renamed into place once whole, and recipe.json is written
last, so its presence means the copy is complete, even with several copies running at
once. A rerun skips files already there with the source's size, so an interrupted copy
picks up where it stopped. train.py --recipe-cache then reads the copy, and refuses one
that is incomplete or whose recipe.json differs from the source rather than quietly
falling back to S3.

Assumes Lance data files and manifests are immutable once written, which Lance
guarantees: a new version writes new files. A recipe directory may be recompiled in
place, so when the cached recipe.json differs from the source, the recipe's own files
are copied again whatever their size.
"""

import argparse
import dataclasses
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.fs

from ..tokenizer import ShardStore, open_dataset
from ..transfer import (
    DEFAULT_WORKERS,
    LANCE_DATA_DIRECTORY,
    FileCopy,
    copy_files,
    lance_files,
    list_files,
    read_bytes,
    shared_filesystem,
    tree_copies,
    write_atomically,
)
from .metadata import DEFAULT_ROOT, INFO_FILE, column_uri
from .recipe import RECIPE_FILE, Recipe, load_recipe

DATA_DIRECTORY = LANCE_DATA_DIRECTORY


def cache_path(uri: str, cache: Path) -> str:
    """
    Where an s3:// URI lives in the cache. Local paths are returned as they are, since
    reading them needs no copy
    """
    if not uri.startswith("s3://"):
        return uri

    return str(Path(cache).absolute() / uri.removeprefix("s3://").strip("/"))


def recipe_copies(
    recipe: Recipe, cache: Path, recipe_changed: bool, workers: int
) -> list[FileCopy]:
    """
    Every file training reads for this recipe, except recipe.json itself, once per
    cache destination: URIs that differ only by a trailing slash map to the same files,
    and copying one file twice at once would race. The recipe's own files are forced
    when recipe.json changed, since a recompile rewrites them in place
    """
    fragments: dict[tuple[str, int], set[int]] = {}
    selections: set[str] = set()

    for phase in recipe.phases:
        for cursor in phase.cursors:
            fragments.setdefault(
                (cursor.dataset, cursor.dataset_version), set()
            ).update(fragment.fragment_id for fragment in cursor.fragments)
            selections.update(fragment.selection for fragment in cursor.fragments)

    copies: dict[str, FileCopy] = {}

    def add(store: str, files: dict[str, int | None], force: bool) -> None:
        if not store.startswith("s3://"):
            return  # read in place

        filesystem, root = shared_filesystem(store)

        for copy in tree_copies(
            filesystem, root, cache_path(store, cache), files, force
        ):
            copies.setdefault(copy.destination, copy)

    add(recipe.uri, dict.fromkeys(sorted(selections)), force=recipe_changed)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        listed = pool.map(
            lambda item: (item[0][0], lance_files(item[0][0], item[0][1], item[1])),
            fragments.items(),
        )

        for uri, files in listed:
            add(uri, files, force=False)

    return list(copies.values())


def copy_recipe(uri: str, cache: Path, workers: int = DEFAULT_WORKERS) -> Recipe:
    """
    Copies a recipe and the files it reads into the cache, recipe.json last. Returns
    the recipe as loaded from the source
    """
    # One read of recipe.json for both the file list and the commit point, so the
    # recipe.json written to the cache names exactly the files copied for it, even if
    # the source is recompiled during the copy
    uri = ShardStore(uri).uri  # local paths made absolute, as recipes record them
    filesystem, root = shared_filesystem(uri)
    source_recipe_bytes = read_bytes(filesystem, f"{root.rstrip('/')}/{RECIPE_FILE}")
    recipe = Recipe.from_dict(json.loads(source_recipe_bytes), uri=uri)

    cached_recipe = Path(cache_path(recipe.uri, cache)) / RECIPE_FILE
    recipe_changed = (
        not cached_recipe.is_file() or cached_recipe.read_bytes() != source_recipe_bytes
    )
    if recipe_changed and cached_recipe.is_file():
        # Without a complete recipe.json the cache can't be used until this finishes
        cached_recipe.unlink()

    copies = recipe_copies(recipe, cache, recipe_changed, workers)
    known = sum(copy.size or 0 for copy in copies)
    print(f"cache: {len(copies)} files, {known / 1e9:.1f} GB of known size", flush=True)
    copy_files(copies, pyarrow.fs.LocalFileSystem(), workers=workers, label="cache")

    # The commit point: written only once every file it names is in place
    write_atomically(cached_recipe, source_recipe_bytes)
    print(f"cache: {recipe.uri} -> {cached_recipe.parent}", flush=True)

    return recipe


def copy_columns(
    datasets: Sequence[str],
    kinds: Sequence[str],
    cache: Path,
    meta: str = DEFAULT_ROOT,
    workers: int = DEFAULT_WORKERS,
) -> str:
    """
    Copies the given metadata columns of the given datasets into the cache, each
    column's info.json last (a column without it doesn't exist to readers). Returns
    the meta root to compile with
    """
    copies: list[FileCopy] = []
    infos: list[FileCopy] = []

    def list_column(item: tuple[str, str]) -> dict[str, int]:
        return list_files(*shared_filesystem(column_uri(meta, *item)))

    columns = [(dataset, kind) for dataset in datasets for kind in kinds]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        listings = list(pool.map(list_column, columns))

    for (dataset, kind), files in zip(columns, listings, strict=True):
        if INFO_FILE not in files:
            raise FileNotFoundError(f"{column_uri(meta, dataset, kind)}: no column")

        uri = column_uri(meta, dataset, kind)
        filesystem, root = shared_filesystem(uri)
        # info.json is rewritten in place only by a new scorer run with the same
        # settings, so it is cheap to always refresh; records/ are only provenance
        plain = {
            relative: size
            for relative, size in files.items()
            if relative != INFO_FILE and not relative.startswith("records/")
        }
        copies += tree_copies(filesystem, root, cache_path(uri, cache), plain)
        infos += tree_copies(
            filesystem,
            root,
            cache_path(uri, cache),
            {INFO_FILE: files[INFO_FILE]},
            force=True,
        )

    local = pyarrow.fs.LocalFileSystem()
    copy_files(copies, local, workers=workers, label="columns")
    copy_files(infos, local, workers=workers, label="columns info")

    root = cache_path(meta, cache)
    print(f"columns: {len(columns)} columns of {meta} -> {root}", flush=True)
    return root


def localize_recipe(recipe: Recipe, cache: Path) -> Recipe:
    """
    The recipe with its URI and every cursor's dataset pointing into the cache. Raises
    if the cache doesn't hold a complete copy of this exact recipe
    """
    # A local recipe (one not on S3) stays where it is; its datasets still map into
    # the cache
    local_uri = cache_path(recipe.uri, cache)
    if not (Path(local_uri) / RECIPE_FILE).is_file():
        raise FileNotFoundError(
            f"{local_uri} holds no complete copy of {recipe.uri}; run "
            f"python -m src.recipe.cache --recipe {recipe.uri} --cache {cache}"
        )

    cached = load_recipe(local_uri)
    if cached.to_dict() != recipe.to_dict():
        raise ValueError(
            f"{local_uri}/{RECIPE_FILE} differs from {recipe.uri}/{RECIPE_FILE}, the "
            "recipe was recompiled; copy it again with python -m src.recipe.cache"
        )

    # The selections, and every selected fragment's data files at their manifest's
    # size. Both come from local files only: the datasets' manifests are in the cache
    missing = [
        f"{local_uri}/{fragment.selection}"
        for phase in recipe.phases
        for cursor in phase.cursors
        for fragment in cursor.fragments
        if not (Path(local_uri) / fragment.selection).is_file()
    ]
    fragments: dict[tuple[str, int], set[int]] = {}

    for phase in recipe.phases:
        for cursor in phase.cursors:
            fragments.setdefault(
                (cursor.dataset, cursor.dataset_version), set()
            ).update(fragment.fragment_id for fragment in cursor.fragments)

    for (uri, version), fragment_ids in fragments.items():
        local = cache_path(uri, cache)
        dataset = open_dataset(local, version)

        for fragment_id in sorted(fragment_ids):
            for data_file in dataset.get_fragment(fragment_id).metadata.files:
                path = Path(local) / DATA_DIRECTORY / data_file.path

                if (
                    not path.is_file()
                    or path.stat().st_size != data_file.file_size_bytes
                ):
                    missing.append(str(path))

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} files of {recipe.uri} are missing from {cache}, "
            f"e.g. {missing[0]}; copy it again with python -m src.recipe.cache"
        )

    return dataclasses.replace(
        recipe,
        uri=local_uri,
        phases=[
            dataclasses.replace(
                phase,
                cursors=[
                    dataclasses.replace(
                        cursor, dataset=cache_path(cursor.dataset, cache)
                    )
                    for cursor in phase.cursors
                ],
            )
            for phase in recipe.phases
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recipe", help="s3:// version 3 recipe")
    parser.add_argument("--columns", nargs="+", help="metadata column kinds to copy")
    parser.add_argument("--datasets", nargs="+", help="whose --columns to copy")
    parser.add_argument("--meta", default=DEFAULT_ROOT, help="metadata root")
    parser.add_argument("--cache", type=Path, required=True, help="cache root")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    arguments = parser.parse_args()

    if (arguments.columns is None) != (arguments.datasets is None):
        parser.error("--columns and --datasets go together")

    if arguments.recipe is None and arguments.columns is None:
        parser.error("give --recipe, or --columns with --datasets")

    if arguments.columns is not None:
        copy_columns(
            arguments.datasets,
            arguments.columns,
            arguments.cache,
            arguments.meta,
            arguments.workers,
        )

    if arguments.recipe is not None:
        recipe = copy_recipe(arguments.recipe, arguments.cache, arguments.workers)
        # Check the copy the same way train.py will
        localize_recipe(recipe, arguments.cache)
        print("cache: verified", flush=True)


if __name__ == "__main__":
    main()
