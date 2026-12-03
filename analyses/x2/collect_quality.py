"""
X2: per-run quality and training-time MaxVio for the runs in a queue file, from
<code>/results.json (bpb and accuracy suites of the standalone eval, as analyses/noise/collect.py
picks them) and the held-out LM loss summary (analyses/heldout/summary.tsv). Login-node safe
(reads JSON only).

    python collect_quality.py queue-reported.txt > quality.json
"""

import csv
import glob
import json
import sys

STAGE1 = "/work/u9216411/acd115198/lab8-stage1"
K = ["base_easy:qa_bpb", "basic_skills:bpb", "mmlu:bpb", "base_easy:qa_rc", "basic_skills", "mmlu"]


def walk(x, path, hit):
    if isinstance(x, dict):
        hit(x, path)
        for k, v in x.items():
            walk(v, f"{path}/{k}", hit)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            walk(v, f"{path}[{i}]", hit)


def run_records():
    for f in sorted(glob.glob(f"{STAGE1}/*/results.json")):
        code = f.split("/")[-2]
        runs = json.load(open(f)).get("runs") or []
        if isinstance(runs, dict):
            runs = [dict(v, run_name=k) for k, v in runs.items() if isinstance(v, dict)]
        for run in runs:
            if isinstance(run, dict):
                name = run.get("run_name") or run.get("run") or run.get("name") or ""
                yield code, name, run


def suites_of(run):
    best = None

    def hit(x, path):
        nonlocal best
        if all(isinstance(x.get(k), (int, float)) for k in ("mmlu:bpb", "mmlu")):
            score = 0 if "in_loop" in path else (2 if "eval" in path or "standalone" in path else 1)
            if best is None or score > best[0]:
                best = (score, x, path)

    walk(run, "", hit)
    return best


def max_vio_of(run):
    """training MaxVio (mean over layers) at the last logged step, if the record has it"""
    found = []

    def hit(x, path):
        v = x.get("max_vio")
        if isinstance(v, (int, float)) and "in_loop" not in path:
            found.append((("final" in path) * 2 + ("last" in path), float(v), path))

    walk(run, "", hit)
    if not found:
        return None, None
    found.sort(key=lambda t: -t[0])
    return found[0][1], found[0][2]


def main() -> None:
    names = [line.split("|")[0] for line in open(sys.argv[1]) if line.strip()]
    heldout = {}
    with open(f"{STAGE1}/analyses/heldout/summary.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            heldout[row["run"]] = row
    records = {name: (code, run) for code, name, run in run_records()}
    out = {}
    for name in names:
        code, run = records.get(name, (None, None))
        entry = {"heldout_loss": float(heldout[name]["loss"]), "code": heldout[name]["code"]}
        if run is not None:
            b = suites_of(run)
            if b:
                entry.update({k: b[1].get(k) for k in K})
                entry["suites_src"] = b[2]
            mv, path = max_vio_of(run)
            entry["train_max_vio"] = mv
            entry["train_max_vio_src"] = path
        if entry.get("mmlu:bpb") is None:
            # tuned seeds evaluated after their results.json was written: the eval's own output
            ckpt = next(line.split("|")[1] for line in open(sys.argv[1]) if line.startswith(name + "|"))
            for f in sorted(glob.glob(f"{ckpt.rsplit('/', 1)[0]}/eval-step19073*/results.json")):
                scores = {s["suite"]: s["score"] for s in json.load(open(f)).get("suites", [])}
                if all(k in scores for k in K):
                    entry.update({k: scores[k] for k in K})
                    entry["suites_src"] = f
                    break
        out[name] = entry
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
