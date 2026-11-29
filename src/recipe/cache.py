"""
A local copy of everything a version 3 recipe reads while training, so the ranks read
/work instead of S3. An s3://<bucket>/<key> URI maps to <cache>/<bucket>/<key>:

    <cache>/<bucket>/<recipe key>/recipe.json             the recipe, as on S3
    <cache>/<bucket>/<recipe key>/selections/...          its selection files
    <cache>/<bucket>/<dataset key>/_versions/, ...        every file of each Lance
                                                          dataset outside data/
    <cache>/<bucket>/<dataset key>/data/<file>.lance      the data files of the
                                                          fragments the recipe selects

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
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.fs

from ..tokenizer import ShardStore, open_dataset, open_filesystem
from .recipe import RECIPE_FILE, Recipe, load_recipe

DATA_DIRECTORY = "data"
# Bytes per read when copying. Each read of an S3 stream is its own ranged GET, so
# small reads are latency bound (pyarrow.fs.copy_files reads 1 MB at a time, ~12 MB/s
# per file); 64 MB keeps a GET's latency small next to its transfer without holding a
# whole data file (over 1 GB) in memory
COPY_BLOCK = 64 * 1024 * 1024


def cache_path(uri: str, cache: Path) -> str:
    """
    Where an s3:// URI lives in the cache. Local paths are returned as they are, since
    reading them needs no copy
    """
    if not uri.startswith("s3://"):
        return uri

    return str(Path(cache).absolute() / uri.removeprefix("s3://").strip("/"))


@dataclasses.dataclass(frozen=True)
class CachedFile:
    # The store (recipe directory or Lance dataset) the file belongs to
    store: str
    # Relative to the store's root
    relative: str
    size: int | None
    # Files of the recipe directory itself, recopied when recipe.json changes
    in_recipe: bool


def dataset_files(uri: str, version: int, fragment_ids: set[int]) -> list[CachedFile]:
    """
    Every file of a Lance dataset outside data/, plus the data files of the given
    fragments at the given version
    """
    filesystem, root = open_filesystem(uri)
    root = root.rstrip("/")
    files: list[CachedFile] = []

    for info in filesystem.get_file_info(pyarrow.fs.FileSelector(root, recursive=True)):
        relative = info.path.removeprefix(root + "/")

        if info.type == pyarrow.fs.FileType.File and not relative.startswith(
            DATA_DIRECTORY + "/"
        ):
            files.append(CachedFile(uri, relative, info.size, in_recipe=False))

    dataset = open_dataset(uri, version)

    for fragment_id in sorted(fragment_ids):
        fragment = dataset.get_fragment(fragment_id)

        if fragment is None:
            raise ValueError(f"{uri} version {version} has no fragment {fragment_id}")

        for data_file in fragment.metadata.files:
            files.append(
                CachedFile(
                    uri,
                    f"{DATA_DIRECTORY}/{data_file.path}",
                    data_file.file_size_bytes,
                    in_recipe=False,
                )
            )

    return files


def recipe_files(recipe: Recipe, workers: int = 16) -> list[CachedFile]:
    """
    Every file training reads for this recipe, except recipe.json itself, once per
    cache destination: URIs that differ only by a trailing slash map to the same files,
    and copying one file twice at once would race
    """
    fragments: dict[tuple[str, int], set[int]] = {}
    files: dict[tuple[str, str], CachedFile] = {}

    def add(file: CachedFile) -> None:
        files.setdefault((file.store.rstrip("/"), file.relative), file)

    for phase in recipe.phases:
        for cursor in phase.cursors:
            key = (cursor.dataset, cursor.dataset_version)
            fragments.setdefault(key, set()).update(
                fragment.fragment_id for fragment in cursor.fragments
            )

            for fragment in cursor.fragments:
                add(CachedFile(recipe.uri, fragment.selection, None, in_recipe=True))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        listed = pool.map(
            lambda item: dataset_files(item[0][0], item[0][1], item[1]),
            fragments.items(),
        )

        for dataset in listed:
            for file in dataset:
                add(file)

    return list(files.values())


def copy_recipe(uri: str, cache: Path, workers: int = 16) -> Recipe:
    """
    Copies a recipe and the files it reads into the cache, recipe.json last. Returns
    the recipe as loaded from the source
    """
    # One read of recipe.json for both the file list and the commit point, so the
    # recipe.json written to the cache names exactly the files copied for it, even if
    # the source is recompiled during the copy
    source_store = ShardStore(uri)
    source_recipe_bytes = _read_bytes(source_store, RECIPE_FILE)
    recipe = Recipe.from_dict(json.loads(source_recipe_bytes), uri=source_store.uri)
    files = [
        file for file in recipe_files(recipe, workers) if file.store.startswith("s3://")
    ]
    mode = _file_mode()

    cached_recipe = Path(cache_path(recipe.uri, cache)) / RECIPE_FILE
    recipe_changed = (
        not cached_recipe.is_file() or cached_recipe.read_bytes() != source_recipe_bytes
    )
    if recipe_changed and cached_recipe.is_file():
        # Without a complete recipe.json the cache can't be used until this finishes
        cached_recipe.unlink()

    filesystems = {store: open_filesystem(store) for store in {f.store for f in files}}
    total_bytes = sum(file.size or 0 for file in files)
    start = time.perf_counter()
    copied_bytes = 0
    skipped = 0

    print(
        f"cache: {len(files)} files, {total_bytes / 1e9:.1f} GB of known size",
        flush=True,
    )

    def copy(file: CachedFile) -> int:
        filesystem, root = filesystems[file.store]
        source = f"{root.rstrip('/')}/{file.relative}"
        destination = Path(cache_path(file.store, cache)) / file.relative
        size = file.size

        if size is None:
            info = filesystem.get_file_info(source)

            if info.type != pyarrow.fs.FileType.File:
                raise FileNotFoundError(f"{file.store}/{file.relative}")

            size = info.size

        reuse = not (file.in_recipe and recipe_changed)
        if reuse and destination.is_file() and destination.stat().st_size == size:
            return -1

        _copy_atomically(filesystem, source, destination, size, mode)
        return size

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, size in enumerate(pool.map(copy, files), start=1):
            if size < 0:
                skipped += 1
            else:
                copied_bytes += size

            if index % 200 == 0 or index == len(files):
                seconds = time.perf_counter() - start
                print(
                    f"cache: {index}/{len(files)} files, {skipped} already cached, "
                    f"{copied_bytes / 1e9:.1f} GB copied in {seconds:.0f} s "
                    f"({copied_bytes / 1e6 / max(seconds, 1e-9):.0f} MB/s)",
                    flush=True,
                )

    # The commit point: written only once every file it names is in place
    _write_atomically(cached_recipe, source_recipe_bytes, mode)
    print(f"cache: {recipe.uri} -> {cached_recipe.parent}", flush=True)

    return recipe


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


def _read_bytes(store: ShardStore, name: str) -> bytes:
    if not store._is_file(store.root / name):
        raise FileNotFoundError(f"no {name} in {store.uri}")

    with store.filesystem.open_input_stream(str(store.root / name)) as stream:
        return stream.read()


def _file_mode() -> int:
    """
    The mode open() would give a new file under the current umask (0o640 for umask
    0o027). mkstemp creates its files 0o600, which would also cut the ACL mask and with
    it the group's read access to the shared cache, so the copies get this mode back.
    Read once before any copy thread starts, since os.umask is process-wide
    """
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def _temporary_beside(destination: Path) -> tuple[int, Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=destination.parent, prefix=f"{destination.name}.", suffix=".tmp"
    )
    return descriptor, Path(name)


def _finish(temporary: Path, destination: Path, size: int, mode: int) -> None:
    os.chmod(temporary, mode)

    if temporary.stat().st_size != size:
        raise OSError(
            f"wrote {temporary.stat().st_size} bytes to {temporary}, expected {size}"
        )

    os.replace(temporary, destination)


def _copy_atomically(
    filesystem: pyarrow.fs.FileSystem,
    source: str,
    destination: Path,
    size: int,
    mode: int,
) -> None:
    """
    Copies source to destination in COPY_BLOCK reads, through a temporary file of its
    own beside the destination, renamed into place once whole. The temporary name is
    unique, so two jobs copying the same file never write into each other's file, and a
    file in the cache is always one job's complete copy
    """
    descriptor, temporary = _temporary_beside(destination)

    try:
        with (
            os.fdopen(descriptor, "wb") as file,
            filesystem.open_input_stream(source) as stream,
        ):
            while block := stream.read(COPY_BLOCK):
                file.write(block)

        _finish(temporary, destination, size, mode)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _write_atomically(destination: Path, data: bytes, mode: int) -> None:
    descriptor, temporary = _temporary_beside(destination)

    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)

        _finish(temporary, destination, len(data), mode)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recipe", required=True, help="s3:// version 3 recipe")
    parser.add_argument("--cache", type=Path, required=True, help="cache root")
    parser.add_argument("--workers", type=int, default=16)
    arguments = parser.parse_args()

    recipe = copy_recipe(arguments.recipe, arguments.cache, arguments.workers)
    # Check the copy the same way train.py will
    localize_recipe(recipe, arguments.cache)
    print("cache: verified", flush=True)


if __name__ == "__main__":
    main()
