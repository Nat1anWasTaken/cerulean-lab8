"""
Build A1's hand-off file, $WORK/lab8-stage1/a1/results.json, from the training logs
(routing metrics: experts per token over training, its distribution) and the standalone
evals' results.json. Run on the login node (reads files only):

    python3 scripts/a1-results.py RUNS.json

RUNS.json lists the runs: [{"run": name, "kind": "tuning"|"seed", "top_p": p,
"seed": s, "logs": [training log, ...in order], "commit": c, "eval_commit": c,
"hardware": "...", "eval_url": url or null}]
"""

import glob
import json
import re
import sys
from pathlib import Path

WORK = Path("/work/u9216411/acd115198/lab8-stage1/a1")
SUITES = ["base_easy:qa_rc", "basic_skills", "mmlu",
          "base_easy:qa_bpb", "basic_skills:bpb", "mmlu:bpb"]


def log_rows(paths):
    rows = {}
    for path in paths:
        for line in open(path, errors="replace"):
            if not line.startswith("step "):
                continue
            values = {}
            for key, value in re.findall(r"(\S+)=(\S+)", line):
                try:
                    values[key] = float(value)
                except ValueError:
                    pass
            if "train/moe/experts_per_token" in values:
                rows[int(values["train/step"])] = values  # a resume overwrites
    return [rows[step] for step in sorted(rows)]


def routing_summary(rows):
    k = [r["train/moe/experts_per_token"] for r in rows]
    n = len(k)
    decile = [k[i * n // 10:(i + 1) * n // 10] for i in range(10)]

    def layer_mean(key):
        return [sum(r[f"train/moe/L{l:02d}/{key}"] for r in rows) / n for l in range(12)]

    hist = [sum(sum(r[f"train/moe/L{l:02d}/active_k{j}"] for l in range(12)) / 12
                for r in rows) / n for j in range(1, 9)]
    last = rows[-1]
    return {
        "experts_per_token_mean": sum(k) / n,
        "experts_per_token_by_decile": [sum(d) / len(d) for d in decile],
        "experts_per_token_final": k[-1],
        "experts_per_token_per_layer_mean": layer_mean("experts_per_token"),
        "experts_per_token_per_layer_final": [
            last[f"train/moe/L{l:02d}/experts_per_token"] for l in range(12)],
        "active_k_fraction_mean": hist,
        "active_k_fraction_final": [
            sum(last[f"train/moe/L{l:02d}/active_k{j}"] for l in range(12)) / 12
            for j in range(1, 9)],
        "selected_mass_mean": sum(
            sum(r[f"train/moe/L{l:02d}/selected_mass"] for l in range(12)) / 12
            for r in rows) / n,
        "max_vio_mean_last_10pct": sum(
            r["train/moe/max_vio"] for r in rows[-max(n // 10, 1):]) / max(n // 10, 1),
        "train_loss_final": last["train/loss"],
        "last_step": int(last["train/step"]),
        "log_points": n,
    }


def standalone_eval(run, step):
    found = sorted(glob.glob(str(WORK / "checkpoints" / run / f"eval-step{step}-*" / "results.json")))
    if not found:
        return None, None
    data = json.loads(Path(found[-1]).read_text())
    return found[-1], {s["suite"]: s["score"] for s in data["suites"] if s["suite"] in SUITES}


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    runs = []
    for item in spec["runs"]:
        rows = log_rows(item["logs"])
        final = rows[-1]["train/step"] if rows else None
        step = item["final_step"]
        path, scores = standalone_eval(item["run"], step)
        runs.append({
            "run_name": item["run"],
            "flock_url": f"https://flock.cerulean.works/cerulean-labs/lab8/runs/{item['run']}",
            "kind": item["kind"],
            "top_p": item["top_p"],
            "seed": item["seed"],
            "hardware": item["hardware"],
            "training_commit": item["commit"],
            "checkpoint_dir": str(WORK / "checkpoints" / item["run"]),
            "final_checkpoint": str(WORK / "checkpoints" / item["run"] / f"step-{step}"),
            "final_step": step,
            "standalone_eval": {
                "eval_run_name": f"eval-{item['run']}",
                "flock_url": item.get("eval_url"),
                "eval_commit": item.get("eval_commit"),
                "results_json": path,
                "suites": scores,
            },
            "routing": routing_summary(rows) if rows else None,
            "notes": item.get("notes"),
        })
    out = dict(spec["header"], runs=runs)
    (WORK / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {WORK / 'results.json'} with {len(runs)} runs")


if __name__ == "__main__":
    main()
