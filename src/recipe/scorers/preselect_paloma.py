"""
Our Paloma-targeted PreSelect classifier (src/recipe/predictive/labels.py): the
probability that a document has high predictive strength for Paloma, scored exactly as
src.recipe.scorers.preselect scores the authors' classifier, from a local file.

    uv run python -m src.recipe.scorers.preselect_paloma \\
        --dataset s3://flock-datasets/dolma-v1_7/wiki/train --fragments all \\
        --classifier /work/.../predictive/classifiers/v1/classifier.bin \\
        --kind preselect_paloma_v1 --run-name score-preselect_paloma_v1-dolma-v1_7-wiki

--kind names the classifier version: info.json records the file's SHA-256, so scoring a
dataset again with another classifier under the same kind is refused. Run it online
(--stage all) on a nano4 compute node; the column is P(__label__1) as float32 in [0, 1].
"""

import argparse
import functools
import hashlib
from pathlib import Path

from .harness import Context, TextScorer, run
from .preselect import NEWLINE_REPLACEMENT, POSITIVE_LABEL, build


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--classifier", required=True, help="classifier.bin from predictive/labels.py"
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 24), b""):
            digest.update(block)

    return digest.hexdigest()


def setup(context: Context) -> TextScorer:
    path = Path(context.arguments.classifier).resolve()
    checksum = sha256(path)
    print(f"{path}: sha256 {checksum}", flush=True)

    return TextScorer(
        info={
            "scorer": "preselect_paloma",
            "classifier_sha256": checksum,
            "label": POSITIVE_LABEL,
            "newline_replacement": NEWLINE_REPLACEMENT,
        },
        build=functools.partial(build, str(path)),
    )


if __name__ == "__main__":
    run(setup, add_arguments)
