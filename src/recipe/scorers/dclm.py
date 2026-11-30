"""
DCLM-Baseline's quality classifier (Li et al., 2024, arXiv:2406.11794): the probability
that a document is "high quality", from the fastText model DCLM-Baseline filtered with,
trained on OpenHermes 2.5 and r/ExplainLikeImFive (__label__hq) against RefinedWeb
(__label__cc).

    uv run python -m src.recipe.scorers.dclm \\
        --dataset s3://flock-datasets/dolma-v1_7/wiki/train --fragments all \\
        --run-name score-dclm-dolma-v1_7-wiki

Takes --stage as src.recipe.scorers.preselect does: fetch downloads the classifier into
the Hugging Face cache and mirrors the fragments, process scores offline, upload copies
the column to --remote. --revision defaults to the commit below, so every stage and
every source scores with the same file even if the repository changes.

How this scores, following DCLM's code (github.com/mlfoundations/dclm, the enricher
classify_fasttext_hq_prob_enricher that baselines/baselines_configs/fasttext_filter.yaml
runs with fasttext_oh_eli5.bin, the file setup.py downloads from this repository):
  - the text: " ".join(content.strip().splitlines()), from classify_fasttext_hq_prob in
    baselines/mappers/enrichers/quality_prediction_enrichers_calc_fasttext.py. No
    lowercasing and no truncation. splitlines also splits on \\r, \\v, \\f, \\x1c-\\x1e,
    \\x85, \\u2028 and \\u2029, not only \\n, and strip drops the ends first, so this is
    not quite preselect's replace("\\n", " ")
  - the value: the same function predicts the top label only (k=1) and returns its
    probability, or 1 minus it when that label is __label__cc. With two labels this is
    P(__label__hq) up to fastText's rounding
  - DCLM-Baseline then kept documents above 0.018112 (quality_filter in that yaml), about
    the top 10% of its RefinedWeb pool. The selection belongs in a compiler here, e.g.
    compilers/dolma_v1_7_preselect.py --score-kind dclm

The column is that value as float32, unclipped as in DCLM. fastText's softmax takes
log(p + 1e-5), so it can reach 1e-5 past either end of [0, 1]: about 2% of wiki scored
-1e-5. Only the ranking matters to the compiler, which breaks such ties at random.

Memory: fastText loads the whole model (2.4 GB) into every worker process, so allow
about 3 GB per --workers.
"""

import argparse
import functools

import fasttext
import numpy

from .harness import Context, TextScorer, run
from .preselect import download_model
from .text import ScoreFunction

REPOSITORY = "mlfoundations/fasttext-oh-eli5"
MODEL_FILE = "openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin"
# The repository's only commit as of 2026-11-30 (main)
REVISION = "cd8b714a90f2dbcd3b02cf5fc972e5d7c7f4f107"
POSITIVE_LABEL = "__label__hq"
NEGATIVE_LABEL = "__label__cc"
LABELS = {POSITIVE_LABEL, NEGATIVE_LABEL}
# Recorded in info.json, so a change to the preprocessing needs a new kind
PREPROCESSING = '" ".join(text.strip().splitlines())'


def build(model_path: str) -> ScoreFunction:
    model = fasttext.load_model(model_path)
    labels = model.get_labels()
    print(f"{model_path}: labels {labels}", flush=True)

    if set(labels) != LABELS:
        raise ValueError(f"{model_path} has labels {labels}, not {sorted(LABELS)}")

    def score(texts: list[str]) -> numpy.ndarray:
        lines = [" ".join(text.strip().splitlines()) for text in texts]
        # A list goes through multilinePredict, one C++ call per batch. k=1 as in DCLM
        predicted_labels, probabilities = model.predict(lines, k=1)
        scores = numpy.empty(len(texts), dtype=numpy.float32)

        for row, (row_labels, row_probabilities) in enumerate(
            zip(predicted_labels, probabilities, strict=True)
        ):
            probability = row_probabilities[0]
            scores[row] = (
                1 - probability if row_labels[0] == NEGATIVE_LABEL else probability
            )

        return scores

    return score


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--revision",
        default=REVISION,
        help=f"{REPOSITORY} revision (default: %(default)s)",
    )


def fetch(context: Context) -> None:
    _, commit = download_model(context.arguments.revision, REPOSITORY, MODEL_FILE)
    print(f"{REPOSITORY} at {commit}", flush=True)


def setup(context: Context) -> TextScorer:
    path, commit = download_model(context.arguments.revision, REPOSITORY, MODEL_FILE)
    print(f"{REPOSITORY} at {commit}", flush=True)

    return TextScorer(
        info={
            "scorer": "dclm",
            "repository": REPOSITORY,
            "revision": commit,
            "file": MODEL_FILE,
            "label": POSITIVE_LABEL,
            "preprocessing": PREPROCESSING,
        },
        build=functools.partial(build, str(path)),
    )


if __name__ == "__main__":
    run(setup, add_arguments, fetch=fetch, kind="dclm")
