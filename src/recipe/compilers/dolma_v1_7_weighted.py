"""
Dolma v1.7's 19 sources at given token fractions instead of OLMo's, for RegMix
(src/regmix): one phase, each source a uniform random sample of its clean documents.

    uv run python -m src.recipe.compilers.dolma_v1_7_weighted \\
        --weights regmix/mixtures/m000.json \\
        --total-tokens 1000341504 --output s3://mix-and-match/recipes/regmix/m000

--weights is a JSON file {source: fraction} with sources named as in
dolma_v1_7.WEIGHTS. A source left out or at 0 gets no tokens and is not even opened.
The fractions must add up to 1 (up to TOLERANCE); they are normalized exactly, so
the recipe's shares are the fractions as given. --dataset-template is as in
dolma_v1_7.py (default: Dolma v1.7 on flock-datasets).

With --weights set to WEIGHTS' own proportions this is dolma_v1_7.py's recipe: the same
budgets, sampled in the same order from the same generator.

Only documents with no Paloma paragraph match (<--kind> == 0) are kept, as in
dolma_v1_7.py, and a source with too few clean tokens for its share is an error.

--exclude-recipes leaves out every document the given recipes select (a URI ending in
/* stands for every recipe under that prefix), for a held-out set no training recipe
reads. The rest of a uniform random sample is itself a uniform random sample, so
excluding uniformly sampled recipes (this compiler's, dolma_v1_7.py's) keeps the
sources' distribution; excluding a quality-filtered one (preselect, DCLM) would not.
recipe.json records the excluded recipes with their recipe_sha256, and every recipe of
this compiler records selections_sha256, the digest of the documents it selects:

    uv run python -m src.recipe.compilers.dolma_v1_7_weighted \\
        --weights regmix/fit-a/fit-code5.json --total-tokens 40000000 --margin 0 \\
        --exclude-recipes 's3://mix-and-match/recipes/regmix/fit-a/*' \\
        --output s3://mix-and-match/recipes/regmix/fit-a/fit-code5-heldout-40m-v1

src.regmix.compile compiles many mixtures in one process through open_clean and
select, opening the sources once instead of once per recipe.
"""

import argparse
import json
from pathlib import Path

from ..compile import Context, Docs, Source, run
from ..recipe import selections_sha256
from .dolma_v1_7 import DEFAULT_TEMPLATE, PLACEHOLDER, WEIGHTS

# Sampled fractions are rounded floats, so their sum is 1 only up to rounding
TOLERANCE = 1e-6


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-template",
        default=DEFAULT_TEMPLATE,
        help=f"Lance dataset of every Dolma source, with {PLACEHOLDER} in it",
    )
    parser.add_argument(
        "--weights",
        # A str, not a Path: the recipe records the arguments as JSON
        required=True,
        help="JSON file {source: fraction of the recipe's tokens}",
    )
    parser.add_argument(
        "--kind",
        default="paloma_decontamination",
        help="metadata column from the paloma_decontamination scorer",
    )
    parser.add_argument(
        "--exclude-recipes",
        nargs="+",
        default=[],
        metavar="URI",
        help="select none of the documents these recipes select; <prefix>/* is every "
        "recipe under <prefix>",
    )


def load_weights(path: str | Path) -> dict[str, float]:
    """The sources with a positive fraction, in WEIGHTS order, checked"""
    given = json.loads(Path(path).read_text())

    unknown = set(given) - set(WEIGHTS)

    if unknown:
        raise ValueError(f"{path}: not Dolma v1.7 sources: {sorted(unknown)}")

    for name, fraction in given.items():
        # Also rejects NaN, which fails every comparison
        if not 0 <= fraction <= 1:
            raise ValueError(f"{path}: {name} has fraction {fraction}, not in [0, 1]")

    total = sum(given.values())

    if abs(total - 1) > TOLERANCE:
        raise ValueError(f"{path}: fractions add up to {total:.9f}, not 1")

    # WEIGHTS order, so the samples come off the generator in dolma_v1_7.py's order
    return {name: given[name] for name in WEIGHTS if given.get(name, 0) > 0}


def open_clean(
    context: Context, names: list[str]
) -> tuple[dict[str, Source], dict[str, Docs]]:
    """
    Opens the named sources (in the order given) and their clean documents
    """
    arguments = context.arguments
    template = arguments.dataset_template

    if PLACEHOLDER not in template:
        raise ValueError(f"--dataset-template must contain {PLACEHOLDER}")

    sources = context.open_many(
        {name: template.replace(PLACEHOLDER, name) for name in names},
        columns=[arguments.kind],
    )
    clean = {
        name: source.where(arguments.kind, lambda matches: matches == 0)
        for name, source in sources.items()
    }
    return sources, clean


def select(
    context: Context,
    sources: dict[str, Source],
    clean: dict[str, Docs],
    weights: dict[str, float],
) -> None:
    """
    One phase with a cursor per weighted source, sampled from context's generator in
    weights' order (load_weights gives WEIGHTS order)
    """
    # Normalizes, rounding each share up: the same split dolma_v1_7.py does
    budgets = context.split(weights)

    # Check every source before selecting any, so one run lists all that fall short
    short = []

    for name, budget in budgets.items():
        source, documents = sources[name], clean[name]
        print(
            f"{name}: {documents.tokens:,} of {source.tokens:,} tokens clean, "
            f"needs {budget:,} ({budget / context.target:.3%} of the recipe)",
            flush=True,
        )

        if documents.tokens < budget:
            short.append(
                f"{name} ({source.dataset}, {len(source.fragment_ids)} fragments): "
                f"{documents.tokens:,} clean tokens, needs {budget:,}"
            )

    if short:
        raise ValueError(
            "sources too small for their share; score more of their fragments:\n  "
            + "\n  ".join(short)
        )

    context.phase("main")

    for name, budget in budgets.items():
        context.cursor(name, clean[name].sample(budget))


def exclude(context: Context, clean: dict[str, Docs], uris: list[str]) -> None:
    """
    Removes from clean, in place, every document the recipes at uris select, and
    records the recipes in recipe.json
    """
    excluded, records = context.recipe_documents(uris)

    for name, documents in clean.items():
        if name in excluded:
            remaining = context.subtract(documents, excluded[name])
            print(
                f"{name}: excluding {documents.documents - remaining.documents:,} of "
                f"{documents.documents:,} clean documents, "
                f"{remaining.tokens:,} tokens left",
                flush=True,
            )
            clean[name] = remaining

    context.record["exclude_recipes"] = records
    print(f"excluded the documents of {len(records)} recipes", flush=True)


def record_selections(context: Context) -> None:
    """recipe.json's selections_sha256, over the cursors in recipe order"""
    context.record["selections_sha256"] = selections_sha256(
        (
            cursor.phase,
            cursor.name,
            cursor.documents.source.dataset,
            cursor.documents.source.version,
            cursor.documents.selections,
        )
        for cursor in context.cursors
    )


def compile(context: Context) -> None:
    weights = load_weights(context.arguments.weights)
    sources, clean = open_clean(context, list(weights))

    if context.arguments.exclude_recipes:
        exclude(context, clean, context.arguments.exclude_recipes)

    select(context, sources, clean, weights)
    record_selections(context)


if __name__ == "__main__":
    run(compile, add_arguments)
