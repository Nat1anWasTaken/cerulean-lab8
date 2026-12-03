"""X1 (value of learned routing) on held-out LM loss, the Stage 1 primary metric.

Reads the per-run held-out JSON files written by the held-out scorer and, where they
exist, the standalone bpb/accuracy suites. Reports B1 - F1, B1 - F2 and R3's position,
overall and per data source, with z = gap / SE. Login-node safe: it only reads JSON.

    python scripts/analysis/x1_heldout.py \
        --heldout /work/u9216411/acd115198/lab8-stage1/analyses/heldout \
        --out /work/u9216411/acd115198/lab8-stage1/analyses/x1/x1_heldout
"""

import argparse
import json
from pathlib import Path

STAGE1 = Path("/work/u9216411/acd115198/lab8-stage1")

# Reported (tuned where available) 2-seed pair per arm.
ARMS = {
    "B1": ["moe-b1-sigmoid-lossfree-s-10b-seed0", "moe-b1-sigmoid-lossfree-s-10b-seed1"],
    "F1": ["moe-f1-hash-routing-s-10b-seed0-gb200", "moe-f1-hash-routing-s-10b-seed1-gb200"],
    "F2": ["moe-f2-frozen-router-s-10b-seed0-std0.1", "moe-f2-frozen-router-s-10b-seed1-std0.1"],
    "F2@0.02": ["moe-f2-frozen-router-s-10b-seed0", "moe-f2-frozen-router-s-10b-seed1"],
    "R3": ["moe-r3-kmeans-router-s-10b-seed0-decay0.9", "moe-r3-kmeans-router-s-10b-seed1-decay0.9"],
    "R3@0.99": ["moe-r3-kmeans-router-s-10b-seed0", "moe-r3-kmeans-router-s-10b-seed1"],
}
SUITES = ["base_easy:qa_bpb", "basic_skills:bpb", "mmlu:bpb", "base_easy:qa_rc", "basic_skills", "mmlu"]


def suite_scores(run):
    """Standalone eval suites for a run: the earlier X1 bpb summary, else the run's eval dir."""
    prior = json.loads((STAGE1 / "analyses" / "x1" / "x1_summary.json").read_text())["summary"]
    for arm in prior.values():
        for r in arm["runs"]:
            if r["run_name"] == run:
                return {s: r[s] for s in SUITES}
    code = run.split("-")[1]
    found = {}
    for p in (STAGE1 / code / "checkpoints" / run).glob("eval-step*/results.json"):
        found.update({s["suite"]: s["score"] for s in json.loads(p.read_text())["suites"]})
    return found if all(s in found for s in SUITES) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    summary = json.loads((args.heldout / "summary.json").read_text())
    # Pooled seed SD over all 13 experiments = SE of a difference of two 2-seed means.
    SEED_SD = summary["seed_stats"]["all|loss"]["sd_seed"]
    runs = {}
    for arm, names in ARMS.items():
        runs[arm] = []
        for n in names:
            h = json.loads((args.heldout / "out" / "heldout" / f"{n}.json").read_text())
            runs[arm].append({
                "run": n,
                "loss": h["loss"],
                "per_source": {s: v["loss"] for s, v in h["per_source"].items()},
                "tokens": {s: v["tokens"] for s, v in h["per_source"].items()},
                "suites": suite_scores(n),
            })

    mean = lambda xs: sum(xs) / len(xs)
    lines = ["# X1 on held-out LM loss (nats/token, lower is better)", ""]
    out = {"arms": {}, "gaps": {}, "per_source": {}, "bpb": {}}

    lines.append(f"{'arm':8} {'seed0':>8} {'seed1':>8} {'mean':>8} {'|s0-s1|':>8} {'gap':>8} {'z':>6}")
    b1 = mean([r["loss"] for r in runs["B1"]])
    for arm, rs in runs.items():
        m = mean([r["loss"] for r in rs])
        gap = m - b1
        out["arms"][arm] = {"runs": rs, "mean": m, "spread": abs(rs[0]["loss"] - rs[1]["loss"])}
        out["gaps"][arm] = {"gap": gap, "z": gap / SEED_SD}
        lines.append(f"{arm:8} {rs[0]['loss']:8.4f} {rs[1]['loss']:8.4f} {m:8.4f} "
                     f"{abs(rs[0]['loss'] - rs[1]['loss']):8.4f} {gap:+8.4f} {gap / SEED_SD:+6.1f}")
    for ref in ("F1", "F2"):
        full = out["gaps"][ref]["gap"]
        for arm in ("R3", "R3@0.99"):
            rec = 1 - out["gaps"][arm]["gap"] / full
            lines.append(f"{arm} recovers {rec:.0%} of the {ref} -> B1 gap")
            out["gaps"][arm][f"recovered_of_{ref}"] = rec
    d = out["arms"]["R3"]["mean"] - out["arms"]["F2"]["mean"]
    d2 = out["arms"]["F2"]["mean"] - out["arms"]["F2@0.02"]["mean"]
    lines.append(f"F2 std0.1 - std0.02 = {d2:+.4f} (z {d2 / SEED_SD:+.1f})")
    lines.append(f"R3 - F2 = {d:+.4f} (z {d / SEED_SD:+.1f}); "
                 f"R3@0.9 - R3@0.99 = {out['arms']['R3']['mean'] - out['arms']['R3@0.99']['mean']:+.4f}")

    # Per source: gap to B1 and per-source z (per-source pooled seed SD over these 5 pairs).
    # Sources the held-out analysis covers (>= ~150k tokens); smaller ones are too noisy.
    sources = sorted(summary["per_source"], key=lambda s: -runs["B1"][0]["tokens"][s])
    lines += ["", "## Per source: gap to B1 (nats); z = gap / per-source pooled seed SD (all 13 experiments);",
              "## rel = gap / the arm's overall gap; zdev = (gap - overall gap) / per-source seed SD",
              "## (|zdev| >= 2: the arm's routing penalty on this source differs from its average)"]
    lines.append(f"{'source':30} {'tokens':>11} {'B1':>6} {'sd':>6} | " +
                 " | ".join(f"{a:>7} {'z':>4} {'rel':>4} {'zdev':>5}" for a in ("F1", "F2", "R3")))
    for s in sources:
        sd = summary["per_source"][s]["sd_seed"]
        b = mean([r["per_source"][s] for r in runs["B1"]])
        row = {"tokens": runs["B1"][0]["tokens"][s], "b1": b, "seed_sd": sd}
        cells = []
        for a in ("F1", "F2", "R3", "F2@0.02", "R3@0.99"):
            g = mean([r["per_source"][s] for r in runs[a]]) - b
            rel = g / out["gaps"][a]["gap"]
            dev = g - out["gaps"][a]["gap"]
            row[a] = {"gap": g, "z": g / sd, "rel": rel, "dev_from_overall": dev, "z_dev": dev / sd}
            if a in ("F1", "F2", "R3"):
                cells.append(f"{g:+7.4f} {g / sd:4.0f} {rel:4.2f} {dev / sd:+5.1f}")
        out["per_source"][s] = row
        lines.append(f"{s:30} {row['tokens']:11,} {b:6.3f} {sd:6.4f} | " + " | ".join(cells))

    # Secondary: bpb suites.
    lines += ["", "## Secondary: standalone bpb and accuracy suites (2-seed means; gap to B1)"]
    lines.append(f"{'arm':8} " + " ".join(f"{s:>16}" for s in SUITES) + f" {'mean_bpb':>9} {'gap':>8}")
    for arm, rs in runs.items():
        have = [r["suites"] for r in rs if r["suites"]]
        if not have:
            continue
        m = {s: mean([h[s] for h in have]) for s in SUITES}
        m["mean_bpb"] = mean([m[s] for s in SUITES[:3]])
        m["mean_acc"] = mean([m[s] for s in SUITES[3:]])
        m["n_seeds"] = len(have)
        m["per_seed_mean_bpb"] = [mean([h[s] for s in SUITES[:3]]) for h in have]
        out["bpb"][arm] = m
    for arm, m in out["bpb"].items():
        g = m["mean_bpb"] - out["bpb"]["B1"]["mean_bpb"]
        m["gap_mean_bpb"] = g
        lines.append(f"{arm:8} " + " ".join(f"{m[s]:16.4f}" for s in SUITES) +
                     f" {m['mean_bpb']:9.4f} {g:+8.4f}  (n={m['n_seeds']}; bpb seed SD 0.011 -> z {g / 0.0111:+.1f})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(out, indent=2))
    args.out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
