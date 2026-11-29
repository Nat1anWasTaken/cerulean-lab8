"""
Random Dolma v1.7 mixtures for RegMix proxies, as the paper's
mixture_config/synthesize_mixture.py samples them:

    uv run python -m src.regmix.sample --count 512 --output regmix/mixtures

writes <output>/mixtures.csv (one row per mixture: name, strength, a fraction per
source) and <output>/<name>.json for src.recipe.compilers.dolma_v1_7_weighted.

Each mixture is drawn from Dirichlet(strength * prior):

  - prior is OLMo 7B-v1.7's mix (dolma_v1_7.WEIGHTS) raised to --temperature and
    renormalized; 0.5 flattens it, so small sources get explored too.
  - strength is one of 15 values log-spaced over [--min-strength, --max-strength],
    picked uniformly. Small strengths give sparse mixtures (a few sources take nearly
    everything), large ones give mixtures close to the prior.

Then, as in the paper's script, fractions under --minimum are set to 0 and the rest
renormalized, and a mixture is rejected if any source's fraction exceeds its cap.
Unlike it, the fractions are not rounded to multiples of --minimum: they are
continuous, so duplicates don't occur, and the recipe then gets exactly these numbers.

A source's cap is how much of a --final-tokens run it can fill with at most --epochs
passes over all of it, from Dolma v1.7's full size (AVAILABLE), not from our stores,
which only hold about each source's share of a 30B recipe (--available overrides
this). The proxies use the same caps, so they only explore mixtures the final run could
actually train on. fit.py samples its candidates with the same function.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy

from ..recipe.compilers.dolma_v1_7 import WEIGHTS

SOURCES = list(WEIGHTS)

# OLMo sampled each source at this fraction of Dolma v1.7 (the card's "Sample
# Proportion"); every source not listed was used once. WEIGHTS is size x proportion, so
# dividing gives each source's full size in billions of (OLMo tokenizer) tokens
SAMPLE_PROPORTION = {
    "cc_en_head": 0.5,
    "cc_en_middle": 0.5,
    "cc_en_tail": 0.5,
    "wiki": 2.0,
}
AVAILABLE = {
    name: weight / SAMPLE_PROPORTION.get(name, 1.0) * 1e9
    for name, weight in WEIGHTS.items()
}

NUM_STRENGTHS = 15


def prior(temperature: float) -> numpy.ndarray:
    weights = numpy.array([WEIGHTS[name] for name in SOURCES]) ** temperature
    return weights / weights.sum()


def caps(
    final_tokens: float, epochs: float, available: dict[str, float] | None = None
) -> numpy.ndarray:
    """Each source's largest fraction: its tokens x epochs / final_tokens, at most 1"""
    available = AVAILABLE if available is None else available
    return numpy.minimum(
        1.0, numpy.array([available[name] for name in SOURCES]) * epochs / final_tokens
    )


def sample(
    count: int,
    random_generator: numpy.random.Generator,
    temperature: float = 0.5,
    min_strength: float = 0.1,
    max_strength: float = 5.0,
    minimum: float = 2e-4,
    final_tokens: float = 100e9,
    epochs: float = 1.0,
    available: dict[str, float] | None = None,
    batch: int = 100_000,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """
    count mixtures (count x len(SOURCES), rows add up to 1) and the strength each was
    drawn with, by rejection in batches
    """
    alpha = prior(temperature)
    upper = caps(final_tokens, epochs, available)
    strengths = numpy.logspace(
        numpy.log10(min_strength), numpy.log10(max_strength), NUM_STRENGTHS
    )
    kept_mixtures, kept_strengths = [], []
    total = drawn = 0

    while total < count:
        # Caps far below the prior reject (nearly) everything; fail instead of spinning
        if drawn >= 20 * batch and total < count * drawn / (1000 * batch):
            raise ValueError(
                f"only {total} of {drawn:,} draws fit the caps; raise --final-tokens' "
                "sources (--available) or lower --final-tokens"
            )

        drawn += batch
        strength = random_generator.choice(strengths, size=batch)
        # Each row has its own strength, but numpy's dirichlet takes one alpha for all
        # rows, so draw Gamma(s * alpha_i) and normalize: that is Dirichlet(s * alpha)
        gammas = random_generator.standard_gamma(strength[:, None] * alpha[None, :])
        sums = gammas.sum(axis=1, keepdims=True)
        # With small alphas every gamma can underflow to 0; drop those rows
        valid = sums[:, 0] > 0
        mixtures = gammas[valid] / sums[valid]
        strength = strength[valid]

        mixtures = numpy.where(mixtures < minimum, 0.0, mixtures)
        mixtures = mixtures / mixtures.sum(axis=1, keepdims=True)

        inside = (mixtures <= upper).all(axis=1)
        kept_mixtures.append(mixtures[inside])
        kept_strengths.append(strength[inside])
        total += int(inside.sum())

    return (
        numpy.concatenate(kept_mixtures)[:count],
        numpy.concatenate(kept_strengths)[:count],
    )


def add_sampling_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--min-strength", type=float, default=0.1)
    parser.add_argument("--max-strength", type=float, default=5.0)
    parser.add_argument("--minimum", type=float, default=2e-4)
    parser.add_argument(
        "--final-tokens",
        type=float,
        default=100e9,
        help="tokens of the run the mixture is for; sets each source's cap",
    )
    parser.add_argument(
        "--epochs", type=float, default=1.0, help="passes over a source the cap allows"
    )
    parser.add_argument(
        "--available",
        type=Path,
        help="JSON file {source: tokens} to cap by instead of Dolma's full sizes, e.g. "
        "our stores' clean tokens for mixtures the existing stores must hold at "
        "--final-tokens (stage 1's 150M/30B reference runs)",
    )


def sampling_options(arguments: argparse.Namespace) -> dict[str, float]:
    return {
        "temperature": arguments.temperature,
        "min_strength": arguments.min_strength,
        "max_strength": arguments.max_strength,
        "minimum": arguments.minimum,
        "final_tokens": arguments.final_tokens,
        "epochs": arguments.epochs,
        "available": (
            None if arguments.available is None
            else json.loads(arguments.available.read_text())
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prefix", default="m", help="mixture names are <prefix>000, <prefix>001, ..."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-olmo",
        action="store_true",
        help="also write OLMo's own mix (dolma_v1_7.WEIGHTS) as mixture 'olmo', the "
        "baseline every RegMix mixture is compared with",
    )
    add_sampling_arguments(parser)
    arguments = parser.parse_args()

    if arguments.output.exists():
        raise FileExistsError(f"{arguments.output} exists; pick a new --output")

    random_generator = numpy.random.default_rng(arguments.seed)
    mixtures, strengths = sample(
        arguments.count, random_generator, **sampling_options(arguments)
    )

    arguments.output.mkdir(parents=True)
    width = max(3, len(str(arguments.count - 1)))

    with open(arguments.output / "mixtures.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["name", "strength", *SOURCES])

        for index, (mixture, strength) in enumerate(zip(mixtures, strengths)):
            name = f"{arguments.prefix}{index:0{width}d}"
            writer.writerow([name, f"{strength:.6g}", *(repr(float(x)) for x in mixture)])
            weights = {
                source: float(x) for source, x in zip(SOURCES, mixture) if x > 0
            }
            (arguments.output / f"{name}.json").write_text(json.dumps(weights, indent=1))

    if arguments.include_olmo:
        olmo = {source: float(x) for source, x in zip(SOURCES, prior(1.0))}
        (arguments.output / "olmo.json").write_text(json.dumps(olmo, indent=1))

        with open(arguments.output / "mixtures.csv", "a", newline="") as file:
            csv.writer(file).writerow(["olmo", "", *(repr(x) for x in olmo.values())])

    (arguments.output / "sampling.json").write_text(
        json.dumps({"count": arguments.count, "seed": arguments.seed}
                   | sampling_options(arguments), indent=1)
    )
    options = sampling_options(arguments)
    upper = caps(arguments.final_tokens, arguments.epochs, options["available"])
    print(f"wrote {arguments.count} mixtures to {arguments.output}")
    print(f"{'source':30s} {'prior':>7s} {'cap':>7s} {'mean':>7s} {'max':>7s} {'zero':>5s}")

    for index, name in enumerate(SOURCES):
        column = mixtures[:, index]
        print(
            f"{name:30s} {prior(arguments.temperature)[index]:7.2%} {upper[index]:7.2%} "
            f"{column.mean():7.2%} {column.max():7.2%} {(column == 0).mean():5.0%}"
        )


if __name__ == "__main__":
    main()
