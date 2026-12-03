"""
X3: summarize misroute.py outputs: oracle gap per run and experiment, confidence strata,
stability (halves of N and of M), seed noise and the relation to held-out loss and bpb.

    python analyze.py --out-dir <x3/out> --quality <x5/quality.json> --heldout <heldout/summary.tsv>
        --groups <x3/groups.json> > summary.txt   (also writes summary.json next to out-dir)

Per run, layer l, target t (only tokens with k_t > 0 at l), with l0 the loss of the router's own
route, R the m_rand random equal-k routes' losses and S the m_swap one-expert swaps':
    gap      = max(0, l0 - min(R u S))            oracle gap (nats), averaged over tokens and layers
    gap_rand = max(0, l0 - min R),  gap_swap = max(0, l0 - min S)
    rate     = P(min(R u S) < l0 - 0.01)          misrouted: a route better by > 0.01 nats exists
    better_rand = mean over R of [R < l0], better_swap = mean over S of [S < l0]
                                                  how often a random route / one-expert swap helps
                                                  (0.5 if the router's route were a random draw)
    p_best   = P(l0 <= every alternative)         1 / (1 + m_rand + m_swap) for a random draw
    adv_rand = mean(R) - l0,  adv_swap = mean(S) - l0   how much the router's route beats alternatives
"""

import argparse
import json
from pathlib import Path

import numpy

TAU = 0.01
METRICS = ["gap", "gap_rand", "gap_swap", "rate", "better_rand", "better_swap", "p_best", "adv_rand", "adv_swap"]


def per_token(loss: numpy.ndarray, k: numpy.ndarray, m_rand: int, m_swap: int, mr=None, ms=None):
    """loss [L, N, C], k [L, N] -> dict metric -> [L, N] (nan where k == 0)"""
    mr = m_rand if mr is None else mr
    ms = m_swap if ms is None else ms
    l0 = loss[..., 0]
    R = loss[..., 1 : 1 + mr]
    S = loss[..., 1 + m_rand : 1 + m_rand + ms]
    alt = numpy.concatenate([R, S], axis=-1)
    out = {
        "gap": numpy.maximum(0, l0 - alt.min(-1)),
        "gap_rand": numpy.maximum(0, l0 - R.min(-1)),
        "gap_swap": numpy.maximum(0, l0 - S.min(-1)),
        "rate": (alt.min(-1) < l0 - TAU).astype(float),
        "better_rand": (R < l0[..., None]).mean(-1),
        "better_swap": (S < l0[..., None]).mean(-1),
        "p_best": (alt.min(-1) >= l0).astype(float),
        "adv_rand": R.mean(-1) - l0,
        "adv_swap": S.mean(-1) - l0,
    }
    mask = k > 0
    return {key: numpy.where(mask, v, numpy.nan) for key, v in out.items()}


def summarize(tok: dict, sel=None) -> dict:
    """mean over layers (each layer's mean over its tokens), tokens restricted to sel"""
    res = {}
    for key, v in tok.items():
        if sel is not None:
            v = v[:, sel]
        res[key] = float(numpy.nanmean(numpy.nanmean(v, axis=1)))
    return res


def spearman(a, b) -> float:
    ra = numpy.argsort(numpy.argsort(a)).astype(float)
    rb = numpy.argsort(numpy.argsort(b)).astype(float)
    return float(numpy.corrcoef(ra, rb)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--quality", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--groups", required=True, help="json: code -> [run, run]")
    p.add_argument("--reference", default="moe-b1-sigmoid-lossfree-s-10b-seed0")
    p.add_argument("--summary", required=True)
    args = p.parse_args()
    out_dir = Path(args.out_dir)
    groups = json.loads(Path(args.groups).read_text())
    quality = json.loads(Path(args.quality).read_text())
    heldout = {}
    for line in Path(args.heldout).read_text().splitlines()[1:]:
        f = line.split("\t")
        heldout[f[0]] = (float(f[3]), float(f[4]))

    ref = numpy.load(out_dir / f"{args.reference}.npz")
    ref_conf = ref["base_maxprob"]
    edges = numpy.quantile(ref_conf, [0.25, 0.5, 0.75])
    ref_bin = numpy.digitize(ref_conf, edges)
    target0 = ref["target"]

    runs = {}
    for code, names in groups.items():
        for name in names:
            f = out_dir / f"{name}.npz"
            if not f.exists():
                print(f"MISSING {name}")
                continue
            z = numpy.load(f)
            meta = json.loads((out_dir / f"{name}.json").read_text())
            assert (z["target"] == target0).all(), name
            mr, ms = meta["m_rand"], meta["m_swap"]
            loss, k = z["loss"], z["k"]
            tok = per_token(loss, k, mr, ms)
            N = loss.shape[1]
            r = {"code": code, "meta": meta, "all": summarize(tok)}
            r["k_mean"] = float(k.mean())
            r["k0_frac"] = float((k == 0).mean())
            r["layers"] = {key: [float(x) for x in numpy.nanmean(v, axis=1)] for key, v in tok.items()}
            # stability: halves of the tokens, halves of the samples
            even = numpy.arange(N) % 2 == 0
            r["half_N"] = [summarize(tok, even)["gap"], summarize(tok, ~even)["gap"]]
            r["half_M"] = summarize(per_token(loss, k, mr, ms, mr // 2, ms // 2))["gap"]
            # token SE of the gap: per-token mean over layers, SE over tokens
            g = numpy.nanmean(tok["gap"], axis=0)
            r["gap_token_se"] = float(numpy.nanstd(g) / numpy.sqrt(numpy.isfinite(g).sum()))
            # confidence strata: B1 seed0's max prob (common reference) and the model's own
            r["by_ref_conf"] = [summarize(tok, ref_bin == b) for b in range(4)]
            own = z["base_maxprob"]
            own_bin = numpy.digitize(own, numpy.quantile(own, [0.25, 0.5, 0.75]))
            r["by_own_conf"] = [summarize(tok, own_bin == b) for b in range(4)]
            r["base_loss_targets"] = float(z["base_loss"].mean())
            q = quality.get(name, {})
            s = q.get("suites", {})
            r["heldout_loss"] = heldout.get(name, (q.get("heldout_loss"), None))[0]
            r["heldout_bpb"] = heldout.get(name, (None, None))[1]
            r["suites"] = s
            if s:
                r["mean_bpb"] = float(numpy.mean([s["base_easy:qa_bpb"], s["basic_skills:bpb"], s["mmlu:bpb"]]))
                r["mean_acc"] = float(numpy.mean([s["base_easy:qa_rc"], s["basic_skills"], s["mmlu"]]))
            r["flock_url"] = q.get("flock_url", f"https://flock.cerulean.works/cerulean-labs/lab8/runs/{name}")
            runs[name] = r

    # ---- per run
    print(f"targets {len(target0)}, B1 seed0 max-prob quartile edges {numpy.round(edges, 3).tolist()}")
    print("\n## Per run (mean over 12 layers; tokens with k>0)")
    hdr = f"{'run':48s} {'k':>5s} {'k0%':>5s} " + " ".join(f"{m:>11s}" for m in METRICS) + f" {'halfN_a':>8s} {'halfN_b':>8s} {'halfM':>8s} {'tokSE':>7s} {'held':>7s}"
    print(hdr)
    for name, r in runs.items():
        a = r["all"]
        print(f"{name:48s} {r['k_mean']:5.2f} {100 * r['k0_frac']:5.1f} " + " ".join(f"{a[m]:11.4f}" for m in METRICS)
              + f" {r['half_N'][0]:8.4f} {r['half_N'][1]:8.4f} {r['half_M']:8.4f} {r['gap_token_se']:7.4f} {r['heldout_loss'] or float('nan'):7.4f}")

    # ---- per experiment
    exps = {}
    for code, names in groups.items():
        rs = [runs[n] for n in names if n in runs]
        if len(rs) < 2:
            continue
        e = {"runs": names}
        for m in METRICS:
            v = [r["all"][m] for r in rs]
            e[m] = float(numpy.mean(v))
            e[m + "_seeds"] = v
        for m in ["heldout_loss", "mean_bpb", "mean_acc", "k_mean", "half_M"]:
            v = [r.get(m) for r in rs]
            e[m] = float(numpy.mean(v)) if all(x is not None for x in v) else None
            e[m + "_seeds"] = v
        e["by_ref_conf"] = [{m: float(numpy.mean([r["by_ref_conf"][b][m] for r in rs])) for m in METRICS} for b in range(4)]
        e["by_own_conf"] = [{m: float(numpy.mean([r["by_own_conf"][b][m] for r in rs])) for m in METRICS} for b in range(4)]
        e["layers_gap"] = numpy.mean([r["layers"]["gap"] for r in rs], axis=0).tolist()
        exps[code] = e

    def pooled_sd(metric, codes):
        d = [(exps[c][metric + "_seeds"][0] - exps[c][metric + "_seeds"][1]) ** 2 / 2 for c in codes]
        return float(numpy.sqrt(numpy.mean(d)))

    codes = list(exps)
    nof = [c for c in codes if c not in ("f1", "f2")]
    sds = {m: pooled_sd(m, codes) for m in METRICS}
    sds_nof = {m: pooled_sd(m, nof) for m in METRICS}
    print("\n## Seed noise of each metric (pooled over experiments; SE of a gap between two 2-seed means = seed SD)")
    for m in METRICS:
        means = numpy.array([exps[c][m] for c in nof])
        F = float(numpy.var(means, ddof=1) / (sds_nof[m] ** 2 / 2))
        print(f"  {m:12s} seed SD all {sds[m]:.5f}  without f1,f2 {sds_nof[m]:.5f}   F (without f1,f2) {F:7.1f}")

    b1 = exps["b1"]
    print("\n## Per experiment (2-seed mean), gap to B1, z = (exp - B1) / pooled seed SD (all 14)")
    print(f"{'exp':4s} {'k':>5s} " + " ".join(f"{m:>9s}" for m in METRICS) + f" {'gap-B1':>8s} {'z':>6s} {'rate-B1':>8s} {'z':>6s} {'held':>7s} {'meanbpb':>8s}")
    order = sorted(codes, key=lambda c: exps[c]["gap"])
    for c in order:
        e = exps[c]
        dg = e["gap"] - b1["gap"]
        dr = e["rate"] - b1["rate"]
        print(f"{c:4s} {e['k_mean']:5.2f} " + " ".join(f"{e[m]:9.4f}" for m in METRICS)
              + f" {dg:+8.4f} {dg / sds['gap']:+6.1f} {dr:+8.4f} {dr / sds['rate']:+6.1f} {e['heldout_loss'] or float('nan'):7.4f} {e['mean_bpb'] or float('nan'):8.4f}")

    print("\n## Oracle gap by token confidence (quartiles of B1 seed0's max next-token prob; Q1 = least confident)")
    print(f"{'exp':4s} " + " ".join(f"{'gap Q' + str(b + 1):>9s}" for b in range(4)) + "  " + " ".join(f"{'rate Q' + str(b + 1):>9s}" for b in range(4)) + "  " + " ".join(f"{'advR Q' + str(b + 1):>9s}" for b in range(4)))
    for c in order:
        e = exps[c]
        print(f"{c:4s} " + " ".join(f"{e['by_ref_conf'][b]['gap']:9.4f}" for b in range(4)) + "  "
              + " ".join(f"{e['by_ref_conf'][b]['rate']:9.4f}" for b in range(4)) + "  "
              + " ".join(f"{e['by_ref_conf'][b]['adv_rand']:9.4f}" for b in range(4)))
    print("\n## Same, quartiles of each model's own max prob")
    for c in order:
        e = exps[c]
        print(f"{c:4s} " + " ".join(f"{e['by_own_conf'][b]['gap']:9.4f}" for b in range(4)) + "  "
              + " ".join(f"{e['by_own_conf'][b]['rate']:9.4f}" for b in range(4)))

    print("\n## Oracle gap per layer (2-seed mean)")
    for c in order:
        print(f"{c:4s} " + " ".join(f"{x:.3f}" for x in exps[c]["layers_gap"]))

    print("\n## Stability")
    names = list(runs)
    a = numpy.array([runs[n]["half_N"][0] for n in names])
    b = numpy.array([runs[n]["half_N"][1] for n in names])
    full = numpy.array([runs[n]["all"]["gap"] for n in names])
    hm = numpy.array([runs[n]["half_M"] for n in names])
    print(f"  N halves (8192 tokens each): Spearman over runs {spearman(a, b):+.3f}, Pearson {numpy.corrcoef(a, b)[0, 1]:+.3f}, mean |a-b| {numpy.abs(a - b).mean():.4f}")
    print(f"  M halved (16+16 routes): Spearman with full M {spearman(full, hm):+.3f}, mean ratio half/full {numpy.mean(hm / full):.3f}")
    ea = numpy.array([exps[c]["gap"] for c in codes])
    eh = numpy.array([exps[c]["half_M"] for c in codes])
    print(f"  experiment means, M halved vs full: Spearman {spearman(ea, eh):+.3f}")
    print(f"  token SE of a run's gap (median over runs) {numpy.median([runs[n]['gap_token_se'] for n in names]):.5f}")

    print("\n## Misrouting vs quality (experiment means)")
    for label, cs in (("all 14", codes), ("without f1,f2", nof)):
        cs = [c for c in cs if exps[c]["heldout_loss"] is not None]
        for m in ("gap", "rate", "better_rand", "better_swap", "p_best", "adv_rand", "adv_swap"):
            x = numpy.array([exps[c][m] for c in cs])
            h = numpy.array([exps[c]["heldout_loss"] for c in cs])
            line = f"  {label:14s} {m:12s} vs held-out loss: Spearman {spearman(x, h):+.2f} Pearson {numpy.corrcoef(x, h)[0, 1]:+.2f} (n={len(cs)})"
            cb = [c for c in cs if exps[c]["mean_bpb"] is not None]
            if len(cb) > 3:
                xb = numpy.array([exps[c][m] for c in cb])
                bb = numpy.array([exps[c]["mean_bpb"] for c in cb])
                line += f" | vs mean bpb: Spearman {spearman(xb, bb):+.2f} Pearson {numpy.corrcoef(xb, bb)[0, 1]:+.2f} (n={len(cb)})"
            print(line)
    # within-run: does a lower gap go with lower loss across the 2 seeds of an experiment?
    agree = sum(
        1 for c in codes
        if exps[c]["heldout_loss_seeds"][0] is not None
        and numpy.sign(exps[c]["gap_seeds"][0] - exps[c]["gap_seeds"][1]) == numpy.sign(exps[c]["heldout_loss_seeds"][0] - exps[c]["heldout_loss_seeds"][1])
    )
    print(f"  within-pair: the seed with the lower gap also has the lower held-out loss in {agree}/{len(codes)} pairs")

    Path(args.summary).write_text(json.dumps({"runs": runs, "experiments": exps, "seed_sd": sds, "seed_sd_nof": sds_nof,
                                              "ref_conf_edges": edges.tolist()}, indent=1, default=float))


if __name__ == "__main__":
    main()
