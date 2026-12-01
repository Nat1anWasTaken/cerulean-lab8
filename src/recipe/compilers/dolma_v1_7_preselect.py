"""
Dolma v1.7 in OLMo 7B-v1.7's proportions (the WEIGHTS of compilers/dolma_v1_7.py), each
source drawn from the top --fraction (default 10%) of its clean documents by a score
column, higher is better: --score-kind, by default PreSelect (Shum et al., 2025,
arXiv:2503.00808), or any other such as dclm or preselect_paloma_v1.

    uv run python -m src.recipe.compilers.dolma_v1_7_preselect \\
        --total-tokens 30000000000 --output s3://<bucket>/recipes/dolma-v1_7-preselect-30b

--dataset-template is every source's Lance dataset, as in dolma_v1_7 (default: Dolma
v1.7 on flock-datasets). Run src.recipe.scorers.text_length,
src.recipe.scorers.paloma_decontamination and the --score-kind scorer (e.g.
src.recipe.scorers.preselect) on every dataset first, over the same fragments. Per
source, in this order:

  1. Paloma decontamination, as in dolma_v1_7: drop every document with a paragraph
     that matches Paloma (Paloma App. C.1.1)
  2. the pool: the highest-scored clean documents worth --fraction of the clean
     tokens. One ranking over the whole source, ties broken at random. Tokens, not
     documents, as PreSelect's threshold counts characters (find_threshold.py)
  3. the cursor: the source's share of --total-tokens (plus --margin), split by
     WEIGHTS as in dolma_v1_7
       - the pool holds enough: a uniform random sample of the pool, so what is kept
         is the top --fraction whatever --total-tokens is
       - it does not: a warning, and the top share of the clean documents instead, a
         larger fraction than --fraction (printed). The mixture stays as WEIGHTS says
         and nothing repeats; only the threshold is looser for that source
       - even every clean document is too few: an error, as in dolma_v1_7

--filter-sources limits steps 2-3 to the sources it names (default: every source). The
others skip the pool and take a uniform random sample of all their clean documents, as
dolma_v1_7 does, so their share and their distribution stay those of the unfiltered
recipe. E.g. a classifier trained on web text ranks only the Common Crawl sources:

    --filter-sources cc_en_head,cc_en_middle,cc_en_tail,falcon-refinedweb-filtered,\\
        c4-filtered,cc_news_head,cc_news_middle,cc_news_tail
"""

import argparse
import math

from ..compile import Context, Docs, run
from .dolma_v1_7 import DEFAULT_TEMPLATE, PLACEHOLDER, WEIGHTS


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-template",
        default=DEFAULT_TEMPLATE,
        help=f"Lance dataset of every source, with {PLACEHOLDER} in it",
    )
    parser.add_argument(
        "--paloma-kind",
        default="paloma_decontamination",
        help="metadata column from the paloma_decontamination scorer",
    )
    parser.add_argument(
        "--score-kind",
        default="preselect",
        help="metadata column of the score to rank by, e.g. from the preselect scorer",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.1,
        help="fraction of each source's clean tokens the pool keeps, by score",
    )
    parser.add_argument(
        "--filter-sources",
        type=lambda names: [name for name in names.split(",") if name],
        default=None,
        help="comma-separated sources to rank by score (default: all); the rest "
        "take a uniform sample of their clean documents",
    )


def compile(context: Context) -> None:
    template = context.arguments.dataset_template
    paloma = context.arguments.paloma_kind
    score = context.arguments.score_kind
    fraction = context.arguments.fraction

    if PLACEHOLDER not in template:
        raise ValueError(f"--dataset-template must contain {PLACEHOLDER}")

    if not 0 < fraction <= 1:
        raise ValueError(f"--fraction must be in (0, 1], not {fraction}")

    filtered = context.arguments.filter_sources

    if filtered is None:
        filtered = list(WEIGHTS)

    unknown = sorted(set(filtered) - set(WEIGHTS))

    if unknown:
        raise ValueError(f"--filter-sources names unknown sources: {unknown}")

    print(f"ranking by {score}: {', '.join(filtered)}", flush=True)

    budgets = context.split(WEIGHTS)
    sources = context.open_many(
        {name: template.replace(PLACEHOLDER, name) for name in WEIGHTS},
        columns=[paloma, score],
    )
    clean: dict[str, Docs] = {
        name: source.where(paloma, lambda matches: matches == 0)
        for name, source in sources.items()
    }

    # Check every source before selecting any, so one run lists all that fall short
    too_small = []
    loose = []

    for name, documents in clean.items():
        source = sources[name]
        pool_tokens = math.ceil(documents.tokens * fraction)
        needed = budgets[name] / documents.tokens
        print(
            f"{name}: {documents.tokens:,} of {source.tokens:,} tokens clean "
            f"({1 - documents.tokens / source.tokens:.3%} removed), "
            f"top {fraction:.0%} is {pool_tokens:,}, needs {budgets[name]:,} "
            f"({needed:.1%} of clean)",
            flush=True,
        )

        if documents.tokens < budgets[name]:
            too_small.append(
                f"{name} ({source.dataset}, {len(source.fragment_ids)} fragments): "
                f"{documents.tokens:,} clean tokens, "
                f"needs {budgets[name]:,}"
            )
        elif name in filtered and pool_tokens < budgets[name]:
            loose.append(name)

    if too_small:
        raise ValueError(
            "sources too small for their share even with every clean document; "
            "score more of their fragments:\n  " + "\n  ".join(too_small)
        )

    context.phase("main")
    warnings = []

    # In WEIGHTS order: top and sample share one random generator
    for name in WEIGHTS:
        documents = clean[name]

        if name not in filtered:
            chosen = documents.sample(budgets[name])
        elif name in loose:
            chosen = documents.top(budgets[name], by=score)
            warnings.append(
                f"{name}: top {fraction:.0%} of clean tokens is "
                f"{math.ceil(documents.tokens * fraction):,}, short of its "
                f"{budgets[name]:,}; took the top "
                f"{chosen.tokens / documents.tokens:.1%} instead"
            )
        else:
            pool = documents.top(math.ceil(documents.tokens * fraction), by=score)
            chosen = pool.sample(budgets[name])

        print(
            f"{name}: {chosen.tokens:,} tokens, {chosen.documents:,} documents, "
            f"{chosen.tokens / documents.tokens:.1%} of clean",
            flush=True,
        )
        context.cursor(name, chosen)

    for warning in warnings:
        print(f"warning: {warning}", flush=True)

    if warnings:
        # Budgets scale with --total-tokens, so the tightest source sets the largest
        # one that fits every source in its pool
        scale = min(
            clean[name].tokens * fraction / budgets[name] for name in filtered
        )
        print(
            f"warning: {len(warnings)} of {len(WEIGHTS)} sources took more than the "
            f"top {fraction:.0%}; every source fits in its top {fraction:.0%} up to "
            f"about --total-tokens {scale * context.total_tokens:,.0f}",
            flush=True,
        )


if __name__ == "__main__":
    run(compile, add_arguments)
