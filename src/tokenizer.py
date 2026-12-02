import io
import json
import os
import uuid
from pathlib import Path, PurePosixPath

import lance
import numpy
import pyarrow.fs
from lance import LanceDataset
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from .data import TokenArray

type Offsets = numpy.ndarray[tuple[int], numpy.dtype[numpy.int64]]

# Lance _rowaddr of each document: fragment_id << 32 | row offset inside the fragment
type RowIds = numpy.ndarray[tuple[int], numpy.dtype[numpy.int64]]


def open_filesystem(uri: str) -> tuple[pyarrow.fs.FileSystem, str]:
    """
    The filesystem and root path of a local path or s3:// URI.

    pyarrow's S3 client looks for CA certificates where Debian keeps them, so on RHEL
    hosts (Forerunner1) every request fails TLS verification. FileSystem.from_uri has
    no option for it, so with AWS_CA_BUNDLE set, S3 gets an S3FileSystem built with
    that bundle; the endpoint and keys still come from the usual AWS_* variables
    """
    if "://" not in uri:
        uri = str(Path(uri).absolute())

    ca_bundle = os.environ.get("AWS_CA_BUNDLE")

    if uri.startswith("s3://") and ca_bundle:
        endpoint = os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get(
            "AWS_ENDPOINT_URL"
        )
        filesystem = pyarrow.fs.S3FileSystem(
            endpoint_override=endpoint, tls_ca_file_path=ca_bundle
        )
        return filesystem, uri.removeprefix("s3://").rstrip("/")

    return pyarrow.fs.FileSystem.from_uri(uri)


class ShardStore:
    """
    Files under a local path or s3:// prefix, written atomically: recipes
    (src/recipe/recipe.py), metadata columns (src/recipe/metadata.py), and the version
    1/2 token shard stores prepare.py used to write, which only the converters still
    read: each shard under data/<name>/ with tokens.npy, offsets.npy and row_ids.npy
    """

    def __init__(self, uri: str) -> None:
        if "://" not in uri:
            uri = str(Path(uri).absolute())

        self.uri = uri

        filesystem, root = open_filesystem(uri)

        self.filesystem: pyarrow.fs.FileSystem = filesystem
        self.root = PurePosixPath(root)

    def has_row_ids(self, name: str) -> bool:
        return self._is_file(self._shard_path(name, "row_ids.npy"))

    def read_offsets(self, name: str) -> Offsets:
        return self._load(self._shard_path(name, "offsets.npy"))

    def read_row_ids(self, name: str) -> RowIds:
        return self._load(self._shard_path(name, "row_ids.npy"))

    def read_offsets_slice(self, name: str, start: int, stop: int) -> Offsets:
        return self._load_slice(self._shard_path(name, "offsets.npy"), start, stop)

    def read_tokens_slice(self, name: str, start: int, stop: int) -> TokenArray:
        return self._load_slice(self._shard_path(name, "tokens.npy"), start, stop)

    def has_array(self, name: str) -> bool:
        return self._is_file(self._path(name))

    def read_array(self, name: str) -> numpy.ndarray:
        """
        An .npy file at a path relative to the store root, e.g. meta/<kind>/<shard>.npy
        """
        return self._load(self._path(name))

    def write_array(self, name: str, array: numpy.ndarray) -> None:
        path = self._path(name)
        self.filesystem.create_dir(str(path.parent), recursive=True)

        temporary_path = self._temporary_path(name)
        self._save(temporary_path, array)
        self.filesystem.move(str(temporary_path), str(path))

    def read_json(self, name: str) -> dict[str, object] | None:
        path = self._path(name)

        if not self._is_file(path):
            return None

        with self.filesystem.open_input_stream(str(path)) as stream:
            return json.loads(stream.read())

    def write_json(self, name: str, content: dict[str, object]) -> None:
        self.filesystem.create_dir(str(self._path(name).parent), recursive=True)

        temporary_path = self._temporary_path(name)

        with self.filesystem.open_output_stream(str(temporary_path)) as stream:
            stream.write(json.dumps(content, indent=2).encode())

        self.filesystem.move(str(temporary_path), str(self._path(name)))

    def write_text(self, name: str, content: str) -> None:
        self.filesystem.create_dir(str(self._path(name).parent), recursive=True)

        temporary_path = self._temporary_path(name)

        with self.filesystem.open_output_stream(str(temporary_path)) as stream:
            stream.write(content.encode())

        self.filesystem.move(str(temporary_path), str(self._path(name)))

    def delete_directory(self, name: str) -> None:
        """
        A directory relative to the store root and everything in it, if it exists
        """
        path = str(self._path(name))

        if self.filesystem.get_file_info(path).type == pyarrow.fs.FileType.Directory:
            self.filesystem.delete_dir(path)

    # Paths stay PurePosixPath inside the class; the damn pyarrow only accepts str, so
    # convert with str() right at each pyarrow call

    def _path(self, *parts: str) -> PurePosixPath:
        return self.root.joinpath(*parts)

    def _temporary_path(self, name: str) -> PurePosixPath:
        """
        Where a write goes before it is moved into place. Unique per write, so
        several jobs writing the same file at once (parts of one scorer each making
        info.json) never move each other's half-written copy
        """
        return self._path(f"{name}.{uuid.uuid4().hex}.tmp")

    def _shard_path(self, name: str, *parts: str) -> PurePosixPath:
        return self._path("data", name, *parts)

    def _is_file(self, path: PurePosixPath) -> bool:
        # A missing path doesn't raise, it reports FileType.NotFound
        info = self.filesystem.get_file_info(str(path))
        return info.type == pyarrow.fs.FileType.File

    def _save(self, path: PurePosixPath, array: numpy.ndarray) -> None:
        with self.filesystem.open_output_stream(str(path)) as stream:
            numpy.save(stream, array)

    def _load(self, path: PurePosixPath) -> numpy.ndarray:
        # open_input_file, not open_input_stream: numpy.load needs to seek
        with self.filesystem.open_input_file(str(path)) as file:
            data = file.read()

        return numpy.load(io.BytesIO(data), allow_pickle=False)

    def _load_slice(self, path: PurePosixPath, start: int, stop: int) -> numpy.ndarray:
        """
        Elements [start, stop) of a 1d .npy file, without reading the rest. On S3 the
        seek + read becomes a range request
        """
        with self.filesystem.open_input_file(str(path)) as file:
            version = numpy.lib.format.read_magic(file)

            if version == (1, 0):
                _, _, dtype = numpy.lib.format.read_array_header_1_0(file)
            else:
                _, _, dtype = numpy.lib.format.read_array_header_2_0(file)

            # The data starts right after the header
            file.seek(file.tell() + start * dtype.itemsize)
            data = file.read((stop - start) * dtype.itemsize)

        return numpy.frombuffer(data, dtype=dtype)


def load_tokenizer(name: str) -> PreTrainedTokenizerFast:
    # The local HF cache first: online, from_pretrained also lists the repo's
    # additional_chat_templates on the Hub, and with many jobs starting at once the Hub
    # answers 429 and retries for minutes, past the other ranks' NCCL timeout. The
    # cached files are the same files, so the tokenizer is the same
    try:
        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(name)

    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        raise TypeError(
            f"expected a PreTrainedTokenizerFast tokenizer, got {type(tokenizer).__name__}"
        )

    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("tokenizer must have bos_token_id and eos_token_id")

    return tokenizer


def open_dataset(uri: str, version: int | None = None) -> LanceDataset:
    return lance.dataset(uri, version=version)


def shuffled_fragment_ids(dataset: LanceDataset, seed: int) -> list[int]:
    # Shuffle the real ids: Lance doesn't guarantee they are contiguous 0..N-1.
    # Sort first so the result depends only on the seed, not on listing order
    fragment_ids = sorted(fragment.fragment_id for fragment in dataset.get_fragments())
    random_generator = numpy.random.default_rng(seed)
    return random_generator.permutation(fragment_ids).tolist()
