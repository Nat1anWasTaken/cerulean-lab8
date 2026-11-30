"""
Copying files between S3 and local paths: the one implementation behind every bulk copy
in the repo, so each gets the same speed and the same guarantees.

    src/recipe/cache.py   a recipe, its Lance datasets and metadata columns -> /work
    src/mirror.py         some fragments of a Lance dataset -> a local mirror
    src/stages.py         a local store -> S3 (--stage upload)

What every copy gets:

- Skipping: a destination file that already has the source's size is left alone, so a
  rerun only copies what is missing. Callers whose files can change in place (a
  recompiled recipe) pass force=True for those.
- Atomic files: a local destination is written to a temporary file of its own beside
  it and renamed into place once whole, so a reader (or another job copying the same
  file) never sees half a file. An S3 object only appears when its upload completes.
- Speed: reads of COPY_BLOCK bytes, since each read of an S3 stream is its own ranged
  GET and small reads are latency bound (pyarrow.fs.copy_files reads 1 MB at a time,
  ~12 MB/s per file); a thread pool, since S3 requests release the GIL; and one
  listing of the destination per copy, not a request per file, to decide what to skip.
- Retries: Flock S3 drops requests under load (timeouts, HTTP 499/502), so each file is
  retried RETRIES times with backoff before the copy fails.

Commit points (recipe.json, mirror.json, manifest.json, ...) are the callers' business:
they copy the plain files first and write the commit points after copy_files returns.
"""

import dataclasses
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.fs

from .tokenizer import open_dataset, open_filesystem

# Bytes per read; 64 MB keeps a GET's latency small next to its transfer without
# holding a whole Lance data file (over 1 GB) in memory
COPY_BLOCK = 64 * 1024 * 1024
DEFAULT_WORKERS = 32
RETRIES = 5
RETRY_SECONDS = 10.0
PROGRESS_SECONDS = 30.0
LANCE_DATA_DIRECTORY = "data"


_s3_filesystem: pyarrow.fs.FileSystem | None = None
_s3_lock = threading.Lock()


def shared_filesystem(uri: str) -> tuple[pyarrow.fs.FileSystem, str]:
    """
    open_filesystem, but every s3:// URI shares one filesystem: each new S3 filesystem
    runs the AWS profile's credential process (~5 s), and one serves every bucket of
    the endpoint
    """
    global _s3_filesystem

    if not uri.startswith("s3://"):
        return open_filesystem(uri)

    with _s3_lock:
        if _s3_filesystem is None:
            _s3_filesystem = open_filesystem(uri)[0]

    return _s3_filesystem, uri.removeprefix("s3://").rstrip("/")


def retry[T](function: Callable[[], T], what: str, retries: int = RETRIES) -> T:
    """
    function(), again after an OSError (pyarrow's S3 errors), up to retries more times,
    waiting RETRY_SECONDS, then twice as long each time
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


@dataclasses.dataclass(frozen=True)
class FileCopy:
    source_filesystem: pyarrow.fs.FileSystem
    source: str
    destination: str
    # None looks the size up at the source
    size: int | None = None
    # Copy even if the destination already has this size
    force: bool = False


@dataclasses.dataclass(frozen=True)
class CopyStats:
    files: int
    copied_files: int
    copied_bytes: int
    seconds: float


def list_files(filesystem: pyarrow.fs.FileSystem, root: str) -> dict[str, int]:
    """
    Every file under root (none if root doesn't exist) by path relative to it, with its
    size; one recursive listing
    """
    root = root.rstrip("/")
    selector = pyarrow.fs.FileSelector(root, recursive=True, allow_not_found=True)
    return {
        info.path.removeprefix(root + "/"): info.size
        for info in filesystem.get_file_info(selector)
        if info.type == pyarrow.fs.FileType.File
    }


def lance_files(
    uri: str, version: int, fragment_ids: Iterable[int]
) -> dict[str, int | None]:
    """
    What a copy of a Lance dataset that can read the given fragments needs, by path
    relative to the dataset root with its size: every file outside data/ (manifests,
    transactions, indices), as is, plus the data files of those fragments at that
    version. The copy then opens at the same version with the same fragment ids and row
    addresses; it still lists the other fragments, but reading them fails
    """
    filesystem, root = shared_filesystem(uri)
    files: dict[str, int | None] = {
        relative: size
        for relative, size in list_files(filesystem, root).items()
        if not relative.startswith(LANCE_DATA_DIRECTORY + "/")
    }
    dataset = open_dataset(uri, version)

    for fragment_id in sorted(set(fragment_ids)):
        fragment = dataset.get_fragment(fragment_id)

        if fragment is None:
            raise ValueError(f"{uri} version {version} has no fragment {fragment_id}")

        for data_file in fragment.metadata.files:
            files[f"{LANCE_DATA_DIRECTORY}/{data_file.path}"] = (
                data_file.file_size_bytes
            )

    return files


def tree_copies(
    source_filesystem: pyarrow.fs.FileSystem,
    source_root: str,
    destination_root: str,
    files: Mapping[str, int | None],
    force: bool = False,
) -> list[FileCopy]:
    """
    One FileCopy per file, by path relative to both roots
    """
    source_root = source_root.rstrip("/")
    destination_root = destination_root.rstrip("/")
    return [
        FileCopy(
            source_filesystem,
            f"{source_root}/{relative}",
            f"{destination_root}/{relative}",
            size,
            force,
        )
        for relative, size in files.items()
    ]


def copy_files(
    copies: Sequence[FileCopy],
    destination_filesystem: pyarrow.fs.FileSystem,
    existing: Mapping[str, int] | None = None,
    workers: int = DEFAULT_WORKERS,
    label: str = "copy",
) -> CopyStats:
    """
    Copies every file not already at its destination with its size. existing maps
    destination paths to sizes (e.g. one list_files of the destination); without it, a
    local destination is checked with a stat per file, which costs no request, and an
    S3 one is listed under the deepest directory the destinations share. Prints progress
    every PROGRESS_SECONDS
    """
    local = isinstance(destination_filesystem, pyarrow.fs.LocalFileSystem)

    if existing is None and not local and copies:
        common = os.path.commonpath([os.path.dirname(c.destination) for c in copies])
        existing = {
            f"{common}/{relative}": size
            for relative, size in list_files(destination_filesystem, common).items()
        }

    mode = _file_mode() if local else 0

    def destination_size(path: str) -> int | None:
        if existing is not None:
            return existing.get(path)

        try:
            return os.stat(path).st_size
        except FileNotFoundError:
            return None

    def copy(file: FileCopy) -> int:
        """Bytes copied, or -1 if skipped"""
        size = file.size

        if size is None:
            info = retry(
                lambda: file.source_filesystem.get_file_info(file.source), file.source
            )

            if info.type != pyarrow.fs.FileType.File:
                raise FileNotFoundError(file.source)

            size = info.size

        if not file.force and destination_size(file.destination) == size:
            return -1

        if local:
            retry(
                lambda: _copy_to_local(
                    file.source_filesystem,
                    file.source,
                    Path(file.destination),
                    size,
                    mode,
                ),
                file.source,
            )
        else:
            retry(
                lambda: _copy_to_remote(
                    file.source_filesystem,
                    file.source,
                    destination_filesystem,
                    file.destination,
                    size,
                ),
                file.source,
            )

        return size

    start = time.perf_counter()
    last_print = start
    done = copied_files = copied_bytes = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for size in pool.map(copy, copies):
            done += 1

            if size >= 0:
                copied_files += 1
                copied_bytes += size

            now = time.perf_counter()

            if now - last_print >= PROGRESS_SECONDS or done == len(copies):
                last_print = now
                seconds = now - start
                print(
                    f"{label}: {done}/{len(copies)} files, "
                    f"{done - copied_files} already there, "
                    f"{copied_bytes / 1e9:.2f} GB copied in {seconds:.0f} s "
                    f"({copied_bytes / 1e6 / max(seconds, 1e-9):.0f} MB/s)",
                    flush=True,
                )

    return CopyStats(
        len(copies), copied_files, copied_bytes, time.perf_counter() - start
    )


def write_atomically(destination: Path, data: bytes) -> None:
    """
    A local file written whole or not at all, e.g. a commit point after copy_files
    """
    descriptor, temporary = _temporary_beside(destination)

    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)

        _finish(temporary, destination, len(data), _file_mode())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_bytes(filesystem: pyarrow.fs.FileSystem, path: str) -> bytes:
    def read() -> bytes:
        with filesystem.open_input_stream(path) as stream:
            return stream.read()

    return retry(read, path)


def _copy_to_local(
    filesystem: pyarrow.fs.FileSystem,
    source: str,
    destination: Path,
    size: int,
    mode: int,
) -> None:
    """
    Through a temporary file of its own beside the destination, renamed into place once
    whole. The temporary name is unique, so two jobs copying the same file never write
    into each other's file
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


def _copy_to_remote(
    source_filesystem: pyarrow.fs.FileSystem,
    source: str,
    destination_filesystem: pyarrow.fs.FileSystem,
    destination: str,
    size: int,
) -> None:
    """
    An S3 object only appears once its upload completes, so no temporary is needed.
    S3 has no directories (create_dir there would leave marker objects), other
    filesystems need the parent
    """
    if not isinstance(destination_filesystem, pyarrow.fs.S3FileSystem):
        destination_filesystem.create_dir(destination.rsplit("/", 1)[0], recursive=True)

    with (
        source_filesystem.open_input_stream(source) as stream,
        destination_filesystem.open_output_stream(destination) as output,
    ):
        while block := stream.read(COPY_BLOCK):
            output.write(block)

    written = destination_filesystem.get_file_info(destination).size

    if written != size:
        raise OSError(f"wrote {written} bytes to {destination}, expected {size}")


def _file_mode() -> int:
    """
    The mode open() would give a new file under the current umask (0o640 for umask
    0o027). mkstemp creates its files 0o600, which would also cut the ACL mask and with
    it the group's read access to a shared cache, so copies get this mode back. Read
    before any copy thread starts, since os.umask is process wide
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
