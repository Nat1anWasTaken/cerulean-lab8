"""
X2: rank correlation of each routing diagnostic (out/<run>.json from diagnostics.py) with
quality (held-out LM loss, primary; mean of the three bpb suites, secondary), over the per-seed
checkpoints and over arm means, with and without F1/F2, with bootstrap CIs over arms.
Lightweight (a few dozen numbers): fine on the login node.

    python correlate.py --quality quality.json --diag out [--provisional d2,f2] > correlate.txt
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy

DIAGS = [
    ("coupling", "router-expert coupling (relative norm top-k overlap, 0=chance)"),
    ("coupling_raw", "coupling on raw output norms"),
    ("score_spearman", "Spearman(router score, relative expert norm) per token"),
    ("flip_rate", "route flip rate, step-18050 -> 19073"),
    ("oracle_gap", "oracle gap over 4 random one-expert swaps (nats)"),
    ("oracle_win", "fraction of tokens some swap beats the router"),
    ("swap_cost", "mean loss increase of a random one-expert swap (nats)"),
    ("mi_source", "MI(expert; data source) (nats)"),
    ("mi_source_norm", "MI(expert; source) / H(source)"),
    ("mi_token", "MI(expert; token id bucket) (nats)"),
    ("max_vio", "MaxVio on the held-out subset"),
    ("ept_cv", "CV of experts per token (compute allocation)"),
    ("train_max_vio", "MaxVio at the last logged training step (results.json; partial)"),
]
F_ARMS = {"f1", "f2"}


def rank(x: numpy.ndarray) -> numpy.ndarray:
    order = x.argsort(kind="stable")
    r = numpy.empty(len(x))
    r[order] = numpy.arange(len(x))
    for v in numpy.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y) -> float:
    x, y = numpy.asarray(x, float), numpy.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(numpy.corrcoef(rx, ry)[0, 1])


def boot(arms: list[str], per_arm: dict, diag: str, qual: str, means: bool, reps=2000, seed=0):
    """95% percentile CI of Spearman, resampling arms with replacement (keeping their seeds)"""
    rng = numpy.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.choice(len(arms), len(arms), replace=True)
        xs, ys = [], []
        for i in pick:
            pts = per_arm[arms[i]]
            if means:
                xs.append(numpy.mean([p[diag] for p in pts]))
                ys.append(numpy.mean([p[qual] for p in pts]))
            else:
                xs += [p[diag] for p in pts]
                ys += [p[qual] for p in pts]
        v = spearman(xs, ys)
        if not numpy.isnan(v):
            vals.append(v)
    if len(vals) < reps / 2:
        return float("nan"), float("nan")
    return float(numpy.percentile(vals, 2.5)), float(numpy.percentile(vals, 97.5))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quality", required=True)
    p.add_argument("--diag", required=True)
    p.add_argument("--provisional", default="d2,f2")
    p.add_argument("--json-out", default="")
    p.add_argument("--exclude", default="", help="arms to leave out, e.g. a1,a2,c1,d2")
    args = p.parse_args()
    quality = json.load(open(args.quality))
    rows = []
    for name, q in quality.items():
        f = Path(args.diag) / f"{name}.json"
        if not f.exists():
            print(f"# missing diagnostics: {name}")
            continue
        d = json.load(open(f))
        bpb = [q.get(k) for k in ("base_easy:qa_bpb", "basic_skills:bpb", "mmlu:bpb")]
        row = {"run": name, "arm": q["code"], "loss": q["heldout_loss"],
               "mean_bpb": float(numpy.mean(bpb)) if all(b is not None for b in bpb) else None,
               "train_max_vio": q.get("train_max_vio")}
        for key, _ in DIAGS:
            if key in d:
                row[key] = d[key]
        if row["arm"] in set(filter(None, args.exclude.split(","))):
            continue
        rows.append(row)
    prov = set(args.provisional.split(",")) if args.provisional else set()

    print("# Per-run diagnostics (held-out subset of 2.1M tokens; coupling 262k; oracle 131k)")
    keys = ["loss", "mean_bpb"] + [k for k, _ in DIAGS]
    print("run".ljust(46) + "".join(k[:10].rjust(11) for k in keys))
    for r in sorted(rows, key=lambda r: r["loss"]):
        cells = []
        for k in keys:
            v = r.get(k)
            cells.append(("n/a" if v is None else f"{v:.4f}").rjust(11))
        print(r["run"][:45].ljust(46) + "".join(cells))

    per_arm = defaultdict(list)
    for r in rows:
        per_arm[r["arm"]].append(r)
    print("\n# Arm means (* = provisional configuration)")
    print("arm  n".ljust(8) + "".join(k[:10].rjust(11) for k in keys))
    for arm in sorted(per_arm, key=lambda a: numpy.mean([r["loss"] for r in per_arm[a]])):
        pts = per_arm[arm]
        cells = []
        for k in keys:
            vs = [r.get(k) for r in pts]
            cells.append(("n/a" if any(v is None for v in vs) else f"{numpy.mean(vs):.4f}").rjust(11))
        print(f"{arm}{'*' if arm in prov else ' '} {len(pts)}".ljust(8) + "".join(cells))

    # reliability: how much of a diagnostic's spread across arms is seed noise
    print("\n# Seed reliability of each diagnostic: F = var(arm means) / (seed var / 2); ICC-like")
    for key, _ in DIAGS:
        arms = [a for a in per_arm if len(per_arm[a]) == 2 and all(r.get(key) is not None for r in per_arm[a])]
        if len(arms) < 3:
            continue
        diffs = [per_arm[a][0][key] - per_arm[a][1][key] for a in arms]
        seed_var = numpy.mean(numpy.square(diffs)) / 2
        means = [numpy.mean([r[key] for r in per_arm[a]]) for a in arms]
        F = numpy.var(means, ddof=1) / (seed_var / 2) if seed_var > 0 else float("inf")
        print(f"{key:16s} seed_SD={numpy.sqrt(seed_var):.5f}  SD_arm_means={numpy.std(means, ddof=1):.5f}  F={F:8.1f}  (n_arms={len(arms)})")

    results = {}
    for qual in ("loss", "mean_bpb"):
        print(f"\n# Spearman of each diagnostic vs {qual} (sign: + means a larger diagnostic goes with WORSE quality)")
        print("  95% CI: bootstrap over arms (2000 reps), seeds kept together")
        print("diagnostic".ljust(16) + "  per-seed all          arm-mean all           per-seed no F1/F2     arm-mean no F1/F2")
        for key, _ in DIAGS:
            cells = []
            for drop_f in (False, True):
                arms = sorted(a for a in per_arm
                              if not (drop_f and a in F_ARMS)
                              and all(r.get(key) is not None and r.get(qual) is not None for r in per_arm[a]))
                for means in (False, True):
                    if len(arms) < 4:
                        cells.append("n/a".ljust(24))
                        continue
                    if means:
                        xs = [numpy.mean([r[key] for r in per_arm[a]]) for a in arms]
                        ys = [numpy.mean([r[qual] for r in per_arm[a]]) for a in arms]
                    else:
                        xs = [r[key] for a in arms for r in per_arm[a]]
                        ys = [r[qual] for a in arms for r in per_arm[a]]
                    rho = spearman(xs, ys)
                    lo, hi = boot(arms, per_arm, key, qual, means)
                    results[f"{qual}|{key}|{'nof' if drop_f else 'all'}|{'mean' if means else 'seed'}"] = {
                        "rho": rho, "ci": [lo, hi], "n": len(xs)}
                    cells.append(f"{rho:+.2f} [{lo:+.2f},{hi:+.2f}] n={len(xs):2d}  ".ljust(24))
            print(f"{key:16s}  " + "".join(cells))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"rows": rows, "spearman": results}, indent=1))


if __name__ == "__main__":
    main()
