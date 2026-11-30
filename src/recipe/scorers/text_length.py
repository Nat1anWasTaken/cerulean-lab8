"""
Characters per document: the length of each row's text in Unicode code points (len in
Python), 0 for empty or null text. The compiler turns it into an estimate of the
document's tokens (src/recipe/lengths.py), so a recipe can be compiled straight from
Lance without tokenizing every document first:

    uv run python -m src.recipe.scorers.text_length \\
        --dataset s3://flock-datasets/dolma-v1_7/wiki/train --fragments all \\
        --run-name score-text_length-dolma-v1_7-wiki

Every compiler needs it: text_length > 0 is also what marks a row as a document at all
(prepare.py dropped empty rows, and a column's fill for rows without a value is 0).

Takes --stage (see src/stages.py and harness.py): fetch mirrors the fragments, process
measures offline from --mirror into a local --meta, upload copies the column to
--remote.
"""

import numpy

from .harness import Context, TextScorer, run
from .text import ScoreFunction

KIND = "text_length"


def build() -> ScoreFunction:
    def score(texts: list[str]) -> numpy.ndarray:
        return numpy.fromiter((len(text) for text in texts), numpy.int64, len(texts))

    return score


def setup(context: Context) -> TextScorer:
    return TextScorer(
        info={"scorer": KIND, "unit": "unicode code points"},
        build=build,
        batch_size=4096,
    )


if __name__ == "__main__":
    run(setup, kind=KIND)
