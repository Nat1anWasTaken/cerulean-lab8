"""X1 (value of learned routing): gaps of B1 vs F1 / F2 / R3 from the Stage 1 hand-off files.

Reads each arm's results.json (final standalone evals of the 10B seeds) and the in-loop
evals at steps 4769 / 9538 / 14307 from the seeds' Slurm logs, and prints per-seed suites,
seed means, seed spreads and the gaps to B1. Pure file parsing; no GPU, no checkpoints.

    python3 scripts/analysis/x1_learned_routing.py --out $WORK/lab8-stage1/analyses/x1
"""

import argparse
import json
import re
from pathlib import Path

STAGE1 = Path("/work/u9216411/acd115198/lab8-stage1")
WORK = Path("/work/u9216411/acd115198")
BPB = ["base_easy:qa_bpb", "basic_skills:bpb", "mmlu:bpb"]
ACC = ["base_easy:qa_rc", "basic_skills", "mmlu"]
LOGS = {
    "moe-b1-sigmoid-lossfree-s-10b-seed0": "orca-workspaces/cerulean-lab8/moe-b1-sigmoid-lossfree/logs/moe-b1-sigmoid-lossfree-s-10b-seed0-949018.out",
    "moe-b1-sigmoid-lossfree-s-10b-seed1": "orca-workspaces/cerulean-lab8/moe-b1-sigmoid-lossfree/logs/moe-b1-sigmoid-lossfree-s-10b-seed1-949056.out",
    "moe-f1-hash-routing-s-10b-seed0-gb200": "nat1andotxyz/f1-run-6794814/logs/moe-f1-hash-routing-s-10b-seed0-gb200-950474.out",
    "moe-f1-hash-routing-s-10b-seed1-gb200": "nat1andotxyz/f1-run-6794814/logs/moe-f1-hash-routing-s-10b-seed1-gb200-950507.out",
    "moe-f2-frozen-router-s-10b-seed0": "lab8-stage1/f2/logs/moe-f2-frozen-router-s-10b-seed0-948404.out",
    "moe-f2-frozen-router-s-10b-seed1": "lab8-stage1/f2/logs/moe-f2-frozen-router-s-10b-seed1-948430.out",
    "moe-r3-kmeans-router-s-10b-seed0": "orca-workspaces/cerulean-lab8/moe-r3-kmeans-router/logs/moe-r3-kmeans-router-s-10b-seed0-949121.out",
    "moe-r3-kmeans-router-s-10b-seed1": "orca-workspaces/cerulean-lab8/moe-r3-kmeans-router/logs/moe-r3-kmeans-router-s-10b-seed1-949152.out",
}


def suites_of(run: dict) -> dict:
    """Final standalone-eval suites of one run, whatever key the arm's agent used."""
    for key in ("eval", "standalone_eval"):
        if isinstance(run.get(key), dict) and "suites" in run[key]:
            return run[key]["suites"]
    if isinstance(run.get("final_standalone"), dict):
        return run["final_standalone"]
    raise KeyError(run["run_name"])


def seed_runs(code: str) -> list[dict]:
    data = json.loads((STAGE1 / code / "results.json").read_text())
    out = []
    for run in data["runs"]:
        if run.get("kind") != "seed":
            continue
        s = suites_of(run)
        row = {"run_name": run["run_name"], "seed": run["seed"], "flock_url": run["flock_url"]}
        row.update({k: s[k] for k in BPB + ACC})
        row["mean_bpb"] = sum(s[k] for k in BPB) / 3
        row["mean_acc"] = sum(s[k] for k in ACC) / 3
        out.append(row)
    return sorted(out, key=lambda r: r["seed"])


def in_loop(run_name: str) -> dict:
    """{step: {suite: value}} for the bpb suites of the in-loop evals that reached the log."""
    path = WORK / LOGS[run_name]
    found = {}
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"step (\d+): (eval/.*)", line)
        if not m or "eval/suites/" not in line:
            continue
        vals = dict(re.findall(r"eval/suites/(\S+?)=(\S+)", m.group(2)))
        if all(k in vals for k in BPB):
            found[int(m.group(1))] = {k: float(vals[k]) for k in BPB}
    return found


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--r3-code", default="r3", help="results dir of the R3 arm to use")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    arms = {"B1": seed_runs("b1"), "F1": seed_runs("f1"), "F2": seed_runs("f2"), "R3": seed_runs(args.r3_code)}
    metrics = BPB + ["mean_bpb"] + ACC + ["mean_acc"]
    summary = {}
    for arm, runs in arms.items():
        mean = {k: sum(r[k] for r in runs) / len(runs) for k in metrics}
        spread = {k: max(r[k] for r in runs) - min(r[k] for r in runs) for k in metrics}
        summary[arm] = {"runs": runs, "mean": mean, "spread": spread}

    print(f"{'arm':4} {'run':42} " + " ".join(f"{k[:14]:>14}" for k in metrics))
    for arm, s in summary.items():
        for r in s["runs"]:
            print(f"{arm:4} {r['run_name'][:42]:42} " + " ".join(f"{r[k]:14.4f}" for k in metrics))
        print(f"{arm:4} {'mean':42} " + " ".join(f"{s['mean'][k]:14.4f}" for k in metrics))
        print(f"{arm:4} {'spread |s0-s1|':42} " + " ".join(f"{s['spread'][k]:14.4f}" for k in metrics))

    # Gap = arm - B1 (positive: the arm is worse in bpb). Noise reference: the larger of the
    # two arms' seed spreads, and the min/max gap over the four seed pairings.
    gaps = {}
    print("\nGap vs B1 (arm - B1; bpb > 0 = arm worse)")
    for arm in ("F1", "F2", "R3"):
        gaps[arm] = {}
        for k in metrics:
            pair = [a[k] - b[k] for a in summary[arm]["runs"] for b in summary["B1"]["runs"]]
            g = summary[arm]["mean"][k] - summary["B1"]["mean"][k]
            noise = max(summary[arm]["spread"][k], summary["B1"]["spread"][k])
            gaps[arm][k] = {"gap": g, "pair_min": min(pair), "pair_max": max(pair), "max_spread": noise, "gap_over_spread": g / noise if noise else None}
            print(f"  {arm} {k:18} gap {g:+.4f}  pairs [{min(pair):+.4f}, {max(pair):+.4f}]  max seed spread {noise:.4f}  ratio {g / noise if noise else float('nan'):+.1f}")

    # Fraction of the F2/F1 -> B1 distance that R3 recovers (on mean bpb).
    for ref in ("F1", "F2"):
        d = summary[ref]["mean"]["mean_bpb"] - summary["B1"]["mean"]["mean_bpb"]
        r = summary[ref]["mean"]["mean_bpb"] - summary["R3"]["mean"]["mean_bpb"]
        print(f"R3 recovers {r / d:.0%} of the {ref}->B1 mean-bpb gap")

    # In-loop trajectory of the mean bpb gap.
    traj = {}
    print("\nIn-loop eval (Slurm logs) mean bpb by step; seeds averaged where both are present")
    for arm, s in summary.items():
        per_step = {}
        for r in s["runs"]:
            for step, v in in_loop(r["run_name"]).items():
                per_step.setdefault(step, []).append(sum(v.values()) / 3)
        traj[arm] = {st: {"mean": sum(v) / len(v), "n": len(v), "values": v} for st, v in sorted(per_step.items())}
        print(f"  {arm}: " + "  ".join(f"{st}:{d['mean']:.4f}(n={d['n']})" for st, d in traj[arm].items()))

    (args.out / "x1_summary.json").write_text(json.dumps({"summary": summary, "gaps": gaps, "in_loop": traj}, indent=2))


if __name__ == "__main__":
    main()
