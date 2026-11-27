"""
Predictive strength of every sampled document against the pool's Paloma val ranking,
per-source positives and negatives, and the fastText classifier trained on them.

    uv run python -m src.recipe.predictive.labels \\
        --sample /work/.../predictive/samples/dolma-v1_7-25k \\
        --scores /work/.../predictive/scores --output /work/.../predictive/classifiers/v1

Predictive strength (PreSelect, Eq. 1). The M models have Paloma val macro bits per byte
P_1..P_M; a document has bits per byte b_1..b_M under them. Over the Z = M(M-1)/2 pairs,

    S = (1/Z) * #{ i < j : sign(b_i - b_j) == sign(P_i - P_j) }

so S = 1 when the document orders every pair of models as Paloma does, and S = 0 when it
orders every pair the other way. A pair tied on either side counts as not matching.

Labels, per source (not over the pooled sample, as the paper did): the compilers rank
documents within a source, so the classifier should learn what separates a source's
predictive documents from its other documents, not which source a document is from. In
each source, the top --label-fraction by S are __label__1 and the bottom as many
__label__0, ties broken at random.

fastText as the authors trained theirs (data_processing/fasttext/train_fasttext.py, and
the paper's Table 5 for the epochs): "\\n" becomes " ", wordNgrams 2, lr 0.1, dim 100,
5 epochs. --valid-fraction of each source's labelled documents are held out.

Output in --output:

    strength.parquet    source, row (in the sample), S, and every model's bits per byte
    train.txt valid.txt the fastText files
    classifier.bin      the classifier
    report.json         the models and their Paloma val scores, label counts, held-out
                        accuracy, and per source the rank correlation of P(__label__1)
                        with S over its held-out documents
"""

import argparse
import json
import math
import sys
from pathlib import Path

import fasttext
import numpy
import pandas
import pyarrow.parquet as pq

from ..compile import compiler_record
from ..compilers.dolma_v1_7 import WEIGHTS

MACRO = "eval/paloma@val/macro/bits_per_byte"
POSITIVE, NEGATIVE = "__label__1", "__label__0"


def load_models(scores: Path, exclude: set[str]) -> list[tuple[str, Path, float]]:
    """(name, directory, Paloma val macro) of every model with every source scored"""
    models = []

    for directory in sorted(path for path in scores.iterdir() if path.is_dir()):
        if directory.name in exclude:
            continue

        missing = [name for name in WEIGHTS if not (directory / f"{name}.npz").exists()]
        paloma = directory / "paloma_val.json"

        if missing or not paloma.exists():
            print(f"{directory.name}: incomplete, left out", flush=True)
            continue

        name = json.loads((directory / "model.json").read_text())["model"]
        macro = json.loads(paloma.read_text())["metrics"][MACRO]
        models.append((name, directory, macro))

    if len(models) < 3:
        raise ValueError(f"only {len(models)} complete models in {scores}")

    return models


def predictive_strength(bpb: numpy.ndarray, paloma: numpy.ndarray) -> numpy.ndarray:
    """S per row of bpb [documents, models], against paloma [models]"""
    first, second = numpy.triu_indices(paloma.size, k=1)
    target = numpy.sign(paloma[first] - paloma[second])
    observed = numpy.sign(bpb[:, first] - bpb[:, second])
    return ((observed == target) & (target != 0)).mean(axis=1)


def spearman(first: numpy.ndarray, second: numpy.ndarray) -> float:
    """Spearman's rank correlation: Pearson's of the average ranks (ties share a rank)"""
    ranks = [pandas.Series(values).rank().to_numpy() for values in (first, second)]
    return float(numpy.corrcoef(ranks[0], ranks[1])[0, 1])


def fasttext_line(label: str, text: str) -> str:
    return f"{label} {text.replace(chr(10), ' ')}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sample", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude", nargs="*", default=[], help="model directories")
    parser.add_argument("--label-fraction", type=float, default=0.2)
    parser.add_argument("--valid-fraction", type=float, default=0.1)
    parser.add_argument("--epoch", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--word-ngrams", type=int, default=2)
    parser.add_argument("--dim", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=16)
    arguments = parser.parse_args()

    if not 0 < arguments.label_fraction <= 0.5:
        raise ValueError("--label-fraction must be in (0, 0.5]")

    sample, output = Path(arguments.sample), Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    models = load_models(Path(arguments.scores), set(arguments.exclude))
    paloma = numpy.array([macro for _, _, macro in models])
    generator = numpy.random.default_rng(arguments.seed)
    print("models by Paloma val macro bits per byte:", flush=True)
    for name, _, macro in sorted(models, key=lambda model: model[2]):
        print(f"  {macro:.4f}  {name}", flush=True)

    frames, train_lines, valid_lines = [], [], []
    labels_report: dict[str, dict[str, int]] = {}

    for source in WEIGHTS:
        table = pq.read_table(sample / f"{source}.parquet", columns=["text", "cut_bytes"])
        texts = table.column("text").to_pylist()
        cut_bytes = table.column("cut_bytes").to_numpy()
        bpb = numpy.stack(
            [
                -numpy.load(directory / f"{source}.npz")["logprob"] / math.log(2) / cut_bytes
                for _, directory, _ in models
            ],
            axis=1,
        )
        strength = predictive_strength(bpb, paloma)
        count = len(texts)
        per_class = int(count * arguments.label_fraction)
        # Ascending S, ties in random order
        order = numpy.lexsort((generator.random(count), strength))
        label = numpy.zeros(count, dtype=numpy.int8)
        label[order[-per_class:]] = 1
        label[order[:per_class]] = -1
        valid = generator.random(count) < arguments.valid_fraction

        for row in numpy.flatnonzero(label != 0):
            line = fasttext_line(POSITIVE if label[row] > 0 else NEGATIVE, texts[row])
            (valid_lines if valid[row] else train_lines).append(line)

        frame = pandas.DataFrame(
            {"source": source, "row": numpy.arange(count), "strength": strength,
             "label": label, "valid": valid}
        )
        for index, (_, directory, _) in enumerate(models):
            frame[f"bpb/{directory.name}"] = bpb[:, index]
        frames.append(frame)
        labels_report[source] = {
            "documents": count,
            "per_class": per_class,
            "positive_min_strength": float(strength[order[-per_class]]),
            "negative_max_strength": float(strength[order[per_class - 1]]),
        }
        print(
            f"{source}: S mean {strength.mean():.3f}, top {arguments.label_fraction:.0%} "
            f"from S >= {strength[order[-per_class]]:.3f}, bottom up to "
            f"{strength[order[per_class - 1]]:.3f}",
            flush=True,
        )

    strengths = pandas.concat(frames, ignore_index=True)
    strengths.to_parquet(output / "strength.parquet")
    # Shuffled, so fastText's SGD does not see one source after another
    for name, lines in (("train", train_lines), ("valid", valid_lines)):
        order = generator.permutation(len(lines))
        (output / f"{name}.txt").write_text("\n".join(lines[i] for i in order) + "\n")

    model = fasttext.train_supervised(
        input=str(output / "train.txt"),
        epoch=arguments.epoch,
        lr=arguments.lr,
        wordNgrams=arguments.word_ngrams,
        dim=arguments.dim,
        thread=arguments.threads,
        seed=arguments.seed,
    )
    model.save_model(str(output / "classifier.bin"))
    _, precision, _ = model.test(str(output / "valid.txt"))

    # Rank correlation of P(__label__1) with S over every held-out document of a
    # source, labelled or not: does the classifier order a source as S does?
    correlations = {}
    for source in WEIGHTS:
        table = pq.read_table(sample / f"{source}.parquet", columns=["text"])
        texts = table.column("text").to_pylist()
        frame = strengths[strengths.source == source]
        rows = frame.row[frame.valid].to_numpy()
        lines = [texts[row].replace("\n", " ") for row in rows]
        predicted_labels, probabilities = model.predict(lines, k=2)
        positive = numpy.array(
            [dict(zip(labels, values, strict=True)).get(POSITIVE, 0.0)
             for labels, values in zip(predicted_labels, probabilities, strict=True)]
        )
        correlations[source] = spearman(positive, frame.strength[frame.valid].to_numpy())

    report = {
        "record": compiler_record(main, Path(__file__).resolve(), arguments),
        "models": [{"model": name, "directory": directory.name, "paloma_val_macro": macro}
                   for name, directory, macro in models],
        "labels": labels_report,
        "train_lines": len(train_lines),
        "valid_lines": len(valid_lines),
        "valid_accuracy": precision,
        "valid_spearman_by_source": correlations,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(f"held-out accuracy {precision:.4f}; Spearman(P, S) by source:", flush=True)
    for source, value in correlations.items():
        print(f"  {source:32s} {value:+.3f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
