"""
The Pile (uncopyrighted) in its natural proportions: every clean, deduplicated document
of the scored fragments, no sampling and no per-subset weights.

    uv run python -m src.recipe.compilers.pile \\
        --dataset s3://flock-datasets/pile-uncopyrighted/train \\
        --output s3://<bucket>/recipes/pile-uncopyrighted

Run src.recipe.scorers.text_length, src.recipe.scorers.paloma_decontamination and
src.recipe.scorers.text_hash on the dataset first, over the same fragments. Those are
the first K of a uniform random order of the dataset's fragments, so they hold the
Pile's subsets in their natural proportions; keeping every remaining document keeps
them.

Two rules, in this order:
  1. Paloma decontamination (Paloma App. C.1.1): drop every document with a paragraph
     that matches Paloma, and every copy of it too, i.e. every document with the same
     text_hash. A copy can differ in case or whitespace, which the hash ignores but the
     Paloma match does not, so it could pass the match on its own
  2. exact dedup: of the documents left, keep one per text_hash, a random one of its
     copies (drawn with --seed); copies are the same text anyway

The recipe holds every token that is left, so it sets train.py's budget instead of
following one: --total-tokens is only checked, to fail early if the fragments hold too
little for it (plus --margin). Without it the recipe is just everything that is left.
"""

import argparse

import numpy

from ..compile import Context, Docs, Source, run

SOURCE = "pile"
PALOMA = "paloma_decontamination"
HASH = "text_hash"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", required=True, help="the Pile's Lance dataset")


def clean_unique(source: Source, random_generator: numpy.random.Generator) -> Docs:
    """
    The documents that pass both rules, as one selection over every fragment
    """
    documents = source.all()
    fragment_ids = sorted(documents.selections)
    rows = [documents.selections[f] for f in fragment_ids]
    hashes_by_fragment = source.column(HASH)
    paloma_by_fragment = source.column(PALOMA)

    # One global index over the documents: fragment i's are starts[i] .. starts[i + 1]
    starts = numpy.concatenate([[0], numpy.cumsum([r.size for r in rows])])
    hashes = numpy.concatenate(
        [hashes_by_fragment[f][r] for f, r in zip(fragment_ids, rows, strict=True)]
    )
    matches = numpy.concatenate(
        [paloma_by_fragment[f][r] for f, r in zip(fragment_ids, rows, strict=True)]
    )

    # Rule 1: every copy of a contaminated document goes too
    contaminated = numpy.isin(hashes, numpy.unique(hashes[matches > 0]))
    candidates = numpy.flatnonzero(~contaminated)

    # Rule 2: unique's return_index is each hash's first position, so shuffle first
    # to keep a random copy
    shuffled = random_generator.permutation(candidates)
    _, first = numpy.unique(hashes[shuffled], return_index=True)
    kept = numpy.sort(shuffled[first])

    print(
        f"{source.name}: {hashes.size:,} documents, "
        f"{int(numpy.count_nonzero(matches)):,} match Paloma, "
        f"{int(numpy.count_nonzero(contaminated)):,} dropped with their copies, "
        f"{candidates.size - kept.size:,} duplicates dropped, {kept.size:,} kept",
        flush=True,
    )

    # Back to per-fragment rows
    bounds = numpy.searchsorted(kept, starts)
    selections = {
        fragment_id: rows[i][kept[bounds[i] : bounds[i + 1]] - starts[i]]
        for i, fragment_id in enumerate(fragment_ids)
        if bounds[i + 1] > bounds[i]
    }
    return Docs(source, selections)


def compile(context: Context) -> None:
    source = context.open(SOURCE, context.arguments.dataset, columns=[PALOMA, HASH])
    documents = clean_unique(source, context.random_generator)
    print(
        f"{SOURCE}: {documents.tokens:,} of {source.tokens:,} estimated tokens kept "
        f"({1 - documents.tokens / source.tokens:.3%} removed)",
        flush=True,
    )

    if context.total_tokens is not None and documents.tokens < context.target:
        raise ValueError(
            f"{source.dataset} has {documents.tokens:,} clean unique tokens in "
            f"{len(source.fragment_ids)} fragments, needs {context.target:,.0f} for "
            f"--total-tokens {context.total_tokens:,} with its margin; score more of "
            "its fragments"
        )

    context.phase("main")
    context.cursor(SOURCE, documents)


if __name__ == "__main__":
    run(compile, add_arguments)
