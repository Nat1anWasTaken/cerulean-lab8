"""
Paloma val bits per byte of RegMix proxy runs, read from their training logs
(logs/<run name>-<job id>.out from train.sbatch with --job-name set to the run name,
or logs/<run name>-hq<job id>.<attempt>.out from the HyperQueue runs of 2026-11-30,
mixtures-a's proxies). train.py prints every eval as one console line:

    step 954: eval/paloma@val/paloma:c4_en/bits_per_byte=1.42 ... eval/seconds=12.7

or, since train.py logs evals as Flock's leaderboard reads them,

    step 954: ... eval/suites/paloma:c4_en=1.42 ... eval_time/seconds=12.7

which no longer names the split: these runs all score paloma@val. The per-source values are already the unweighted mean over each source's domains, so
the macro is their plain mean. Each run's last eval is used, or the one at --step.

    uv run python -m src.regmix.results --logs logs 'regmix-150m-1b-*' --csv out.csv
"""

import argparse
import csv
import fnmatch
import re
from pathlib import Path

PATTERN = re.compile(
    r"eval/(?:paloma@val/paloma:([^/\s]+)/bits_per_byte|suites/paloma:([^/\s=]+))=(\S+)"
)
STEP = re.compile(r"^step (\d+): ")
NUM_SOURCES = 9


def read_log(path: Path) -> dict[int, dict[str, float]]:
    """step -> {source: bits per byte} for every complete eval line in one log"""
    evals = {}

    for line in path.read_text(errors="replace").splitlines():
        step = STEP.match(line)
        pairs = PATTERN.findall(line)

        if step and len(pairs) == NUM_SOURCES:
            # One of the two names is set, by the format the line is in
            evals[int(step.group(1))] = {
                old or new: float(value) for old, new, value in pairs
            }

    return evals


def load(
    logs: Path, patterns: list[str], step: int | None = None
) -> dict[str, tuple[int, dict[str, float]]]:
    """
    run name -> (step, {source: bits per byte}). A run resubmitted after a failure has
    several logs (resubmits, HQ attempts); their evals are merged, later ones winning
    """
    by_run: dict[str, list[tuple[tuple[int, int], Path]]] = {}

    for path in logs.glob("*.out"):
        match = re.fullmatch(r"(.+)-(?:hq)?(\d+)(?:\.(\d+))?\.out", path.name)

        if match and any(fnmatch.fnmatch(match.group(1), p) for p in patterns):
            order = (int(match.group(2)), int(match.group(3) or 0))
            by_run.setdefault(match.group(1), []).append((order, path))

    results = {}

    for run, files in sorted(by_run.items()):
        evals: dict[int, dict[str, float]] = {}

        for _, path in sorted(files):
            evals |= read_log(path)

        chosen = step if step is not None else max(evals, default=None)

        if chosen in evals:
            results[run] = (chosen, evals[chosen])

    return results


def macro(sources: dict[str, float]) -> float:
    return sum(sources.values()) / len(sources)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("patterns", nargs="+", help="run name globs")
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--step", type=int)
    parser.add_argument("--csv", type=Path)
    arguments = parser.parse_args()

    results = load(arguments.logs, arguments.patterns, arguments.step)

    if not results:
        raise SystemExit("no finished evals found")

    sources = sorted(next(iter(results.values()))[1])
    rows = [
        [run, step, *(values[s] for s in sources), macro(values)]
        for run, (step, values) in results.items()
    ]

    for row in sorted(rows, key=lambda row: row[-1]):
        print(f"{row[0]:45s} step {row[1]:5d}  macro {row[-1]:.4f}")

    if arguments.csv:
        with open(arguments.csv, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["run", "step", *sources, "macro"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
