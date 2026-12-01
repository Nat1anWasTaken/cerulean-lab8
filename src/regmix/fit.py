"""
Fits RegMix's regressors and picks a mixture (paper Sec. 3.2-3.4, App. E):

    uv run python -m src.regmix.fit --mixtures regmix/mixtures/mixtures.csv \\
        --run-prefix regmix-150m-1b- --output regmix/mixtures/best.json

1. Data: each mixture's fractions (features) and its proxy run's Paloma val bits per
   byte on each of the 9 sources (targets), run name = --run-prefix + mixture name.
2. One regressor per source. LightGBM with the paper's settings (1000 iterations,
   learning rate 1e-2, the rest default) and, as the paper's baseline, ridge with its l2
   weight chosen by 5-fold CV from 1e-3 ... 1e3. The predicted macro is the mean of the 9
   predictions, as the real macro is the mean of the 9 sources.
3. 5-fold cross-validation reports how well each model ranks mixtures it did not see:
   Spearman rho of predicted vs true, per source and for the macro.
4. Simulation: --candidates mixtures from src.regmix.sample (same prior, strengths and
   caps as the proxies), each scored by the LightGBM macro; the mean of the --top-k
   best is the chosen mixture (the paper averages the top 100 for robustness), written
   as JSON for src.recipe.compilers.dolma_v1_7_weighted.
"""

import argparse
import csv
import json
from pathlib import Path

import lightgbm
import numpy
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from . import results, sample
from .sample import SOURCES

LIGHTGBM = {
    "n_estimators": 1000,
    "learning_rate": 1e-2,
    "random_state": 42,
    "verbosity": -1,
}
RIDGE_ALPHAS = [1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3]


def make_model(kind: str):
    if kind == "lightgbm":
        return lightgbm.LGBMRegressor(**LIGHTGBM)

    return RidgeCV(alphas=RIDGE_ALPHAS, cv=5)


def fit_all(kind: str, x: numpy.ndarray, y: numpy.ndarray) -> list:
    """One fitted model per column of y"""
    return [make_model(kind).fit(x, y[:, index]) for index in range(y.shape[1])]


def predict_all(models: list, x: numpy.ndarray) -> numpy.ndarray:
    return numpy.stack([model.predict(x) for model in models], axis=1)


def cross_validate(kind: str, x: numpy.ndarray, y: numpy.ndarray) -> numpy.ndarray:
    """Out-of-fold predictions, same shape as y"""
    predicted = numpy.zeros_like(y)

    for train, test in KFold(5, shuffle=True, random_state=42).split(x):
        predicted[test] = predict_all(fit_all(kind, x[train], y[train]), x[test])

    return predicted


def read_mixtures(paths: list[Path]) -> dict[str, numpy.ndarray]:
    mixtures = {}

    for path in paths:
        with open(path, newline="") as file:
            for row in csv.DictReader(file):
                mixtures[row["name"]] = numpy.array([float(row[s]) for s in SOURCES])

    return mixtures


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mixtures", type=Path, nargs="+", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--step", type=int, help="default: each run's last eval")
    parser.add_argument("--candidates", type=int, default=1_000_000)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    sample.add_sampling_arguments(parser)
    arguments = parser.parse_args()

    mixtures = read_mixtures(arguments.mixtures)
    found = results.load(arguments.logs, [arguments.run_prefix + "*"], arguments.step)
    names = [n for n in mixtures if arguments.run_prefix + n in found]
    missing = len(mixtures) - len(names)
    print(f"{len(names)} mixtures with results ({missing} without)")

    targets = sorted(found[arguments.run_prefix + names[0]][1])
    x = numpy.stack([mixtures[n] for n in names])
    y = numpy.array(
        [[found[arguments.run_prefix + n][1][t] for t in targets] for n in names]
    )
    true_macro = y.mean(axis=1)

    print(f"\n5-fold CV Spearman rho (predicted vs true), {len(names)} mixtures")
    print(f"{'target':40s} {'ridge':>7s} {'lightgbm':>9s}")
    out_of_fold = {kind: cross_validate(kind, x, y) for kind in ("ridge", "lightgbm")}

    for index, target in enumerate([*targets, "macro"]):
        rhos = []

        for kind in ("ridge", "lightgbm"):
            if target == "macro":
                predicted, true = out_of_fold[kind].mean(axis=1), true_macro
            else:
                predicted, true = out_of_fold[kind][:, index], y[:, index]

            rhos.append(spearmanr(predicted, true).statistic)

        print(f"{target:40s} {rhos[0]:7.3f} {rhos[1]:9.3f}")

    models = fit_all("lightgbm", x, y)
    random_generator = numpy.random.default_rng(arguments.seed)
    candidates, _ = sample.sample(
        arguments.candidates, random_generator, **sample.sampling_options(arguments)
    )
    predicted_macro = predict_all(models, candidates).mean(axis=1)
    top = candidates[numpy.argsort(predicted_macro)[: arguments.top_k]]
    chosen = top.mean(axis=0)

    olmo = sample.prior(1.0)
    best_seen = x[numpy.argmin(true_macro)]
    check = predict_all(models, numpy.stack([olmo, best_seen, chosen])).mean(axis=1)
    print(f"\npredicted macro: OLMo mix {check[0]:.4f}, best proxy run "
          f"{check[1]:.4f} (true {true_macro.min():.4f}), chosen {check[2]:.4f}")
    print(f"top-{arguments.top_k} candidates predict {predicted_macro.min():.4f} "
          f"to {numpy.sort(predicted_macro)[arguments.top_k - 1]:.4f}")

    print(f"\n{'source':30s} {'OLMo':>7s} {'chosen':>7s} {'top-k sd':>8s}")

    for index, source in enumerate(SOURCES):
        print(f"{source:30s} {olmo[index]:7.2%} {chosen[index]:7.2%} "
              f"{top[:, index].std():8.2%}")

    if arguments.output:
        weights = {s: float(w) for s, w in zip(SOURCES, chosen / chosen.sum()) if w > 0}
        arguments.output.write_text(json.dumps(weights, indent=1))
        print(f"\nwrote {arguments.output}")


if __name__ == "__main__":
    main()
