"""
Copy a column of a Lance dataset into its metadata column <kind> (src/recipe/metadata.py).

    uv run python -m src.recipe.scorers.lance_column \\
        --dataset s3://<bucket>/fineweb-edu --fragments all --column int_score \\
        --run-name score-int_score-fineweb-edu

FineWeb-Edu ships its classifier's `score` (float) and `int_score` (0-5), so this is a
quality score for free. The rows are scanned fragment by fragment, one column file
per fragment.

Takes --stage (see src/stages.py and harness.py): fetch mirrors the fragments,
process scores from --mirror into a local --meta, upload copies the column to --remote.
"""

import argparse

import numpy

from .harness import ColumnScorer, Context, run


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--column", required=True, help="column of the Lance dataset")
    parser.add_argument("--dtype", help="cast the values, e.g. float32")


def setup(context: Context) -> ColumnScorer:
    column: str = context.arguments.column
    dtype: str | None = context.arguments.dtype

    def transform(values: dict[str, numpy.ndarray]) -> numpy.ndarray:
        return values[column] if dtype is None else values[column].astype(dtype)

    return ColumnScorer(
        info={"scorer": "lance_column", "column": column, "dtype": dtype},
        columns=[column],
        transform=transform,
    )


if __name__ == "__main__":
    # --kind defaults to the column
    run(setup, add_arguments, kind=lambda arguments: arguments.column)
