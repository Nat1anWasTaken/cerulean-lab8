"""
A local copy of some fragments of a Lance dataset, for compute nodes without internet.

    <mirror>/_versions/, _transactions/, ...   every file outside data/, copied as is
    <mirror>/data/<file>.lance                  the data files of the mirrored fragments
    <mirror>/mirror.json                        source URI, version and mirrored fragments

The manifests are the source's, so the mirror opens at the same version with the same
fragment ids and row addresses: row_ids.npy made from the mirror are valid on the
source too. Fragments that were not copied are still listed, but reading them fails, so
callers check mirror.json first.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pyarrow.fs
from lance import LanceDataset

from .tokenizer import open_dataset
from .transfer import (
    copy_files,
    lance_files,
    shared_filesystem,
    tree_copies,
    write_atomically,
)

MIRROR_FILE = "mirror.json"


@dataclass(frozen=True)
class MirrorInfo:
    source: str
    version: int
    fragment_ids: frozenset[int]


def read_mirror(mirror: str) -> MirrorInfo | None:
    path = Path(mirror) / MIRROR_FILE

    if not path.is_file():
        return None

    content = json.loads(path.read_text())
    return MirrorInfo(
        source=content["source"],
        version=int(content["version"]),
        fragment_ids=frozenset(int(i) for i in content["fragment_ids"]),
    )


def fetch_fragments(
    source: str,
    version: int,
    mirror: str,
    fragment_ids: Iterable[int],
    workers: int = 16,
) -> MirrorInfo:
    """
    Copies the source's metadata and the given fragments' data files into the mirror.
    Files already there with the right size are skipped, so a rerun only adds what is
    missing. Run on a host with internet
    """
    existing = read_mirror(mirror)

    if existing is not None and (existing.source, existing.version) != (
        source,
        version,
    ):
        raise ValueError(
            f"{mirror} mirrors {existing.source} version {existing.version}, "
            f"not {source} version {version}; use a different --mirror"
        )

    wanted = sorted(set(fragment_ids))
    filesystem, root = shared_filesystem(source)
    stats = copy_files(
        tree_copies(
            filesystem,
            root,
            str(Path(mirror).absolute()),
            lance_files(source, version, wanted),
        ),
        pyarrow.fs.LocalFileSystem(),
        workers=workers,
        label="mirror",
    )
    copied = stats.copied_bytes

    mirrored = frozenset(wanted) | (existing.fragment_ids if existing else frozenset())
    info = MirrorInfo(source=source, version=version, fragment_ids=mirrored)

    # mirror.json last: it only lists fragments whose files are all there
    write_atomically(
        Path(mirror) / MIRROR_FILE,
        json.dumps(
            {"source": source, "version": version, "fragment_ids": sorted(mirrored)},
            indent=2,
        ).encode(),
    )

    print(
        f"mirrored {len(wanted)} fragments of {source} into {mirror} "
        f"({copied / 1e9:.1f} GB copied, {len(mirrored)} fragments in total)",
        flush=True,
    )
    return info


def open_mirror(mirror: str, source: str, version: int | None = None) -> MirrorInfo:
    """
    The mirror's info, after checking it copies the given source (and version, if
    given). Open the dataset with open_dataset(mirror, info.version)
    """
    info = read_mirror(mirror)

    if info is None:
        raise FileNotFoundError(
            f"no {MIRROR_FILE} in {mirror}; run --stage fetch on a login node first"
        )

    if info.source != source or (version is not None and info.version != version):
        raise ValueError(
            f"{mirror} mirrors {info.source} version {info.version}, "
            f"not {source} version {version}"
        )

    return info


def check_mirrored(info: MirrorInfo, mirror: str, fragment_ids: Iterable[int]) -> None:
    missing = sorted(set(fragment_ids) - info.fragment_ids)

    if missing:
        raise FileNotFoundError(
            f"{mirror} lacks {len(missing)} fragments (e.g. {missing[:5]}); "
            "rerun --stage fetch on a login node"
        )


def open_mirrored_dataset(mirror: str, info: MirrorInfo) -> LanceDataset:
    return open_dataset(str(Path(mirror).absolute()), info.version)
