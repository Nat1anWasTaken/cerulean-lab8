"""
X5: load balance (MaxVio) against held-out LM loss for the Stage 1 10B seed runs.

    python analyze.py   (numpy only; reads out/*.npz from route_load.py and quality.json from
                         collect_quality.py, writes x5_runs.tsv, x5_arms.tsv, x5_summary.json,
                         x5_analysis.txt and frontier.svg next to them)

MaxVio of one layer over a set of tokens (Wang et al. 2024, Loss-Free Balancing):
    load_e  = filled routing slots that went to real expert e (empty and null slots excluded)
    MaxVio  = (max_e load_e - mean_e load_e) / mean_e load_e
so for dynamic-k routers (A1, A2, D2, C1) the reference is the mean real-expert load, whatever the
number of experts per token. Two scopes:
    global  over all 8.39M tokens of the subset at once (the training logger's moe/LNN/max_vio is
            this over the tokens since the last log step)
    batch   per 524,288-token chunk (one training global batch, 128 packed rows), then the mean
            over the 16 chunks
and two summaries over the 12 MoE layers: the mean over layers and the worst layer.
"""

import json
import math
from pathlib import Path

import numpy

X = Path("/work/u9216411/acd115198/lab8-stage1/analyses/x5")
SEED_SD = 0.0015  # pooled seed SD of held-out loss (analyses/heldout/analysis.txt)
BATCH_FORWARDS = 8  # 8 forwards of 16 rows x 4096 = 524,288 tokens
BPB = ["base_easy:qa_bpb", "basic_skills:bpb", "mmlu:bpb"]
ACC = ["base_easy:qa_rc", "basic_skills", "mmlu"]

# The reported (tuned) pair of every arm; label, configuration, provisional?
ARMS = {
    "B0": (["moe-b0-softmax-auxloss-s-10b-seed0", "moe-b0-softmax-auxloss-s-10b-seed1"], "softmax top-4 + aux loss 1e-2", ""),
    "B1": (["moe-b1-sigmoid-lossfree-s-10b-seed0", "moe-b1-sigmoid-lossfree-s-10b-seed1"], "sigmoid top-4 + loss-free bias", ""),
    "B2": (["moe-b2-sqrt-softplus-s-10b-seed0-gb200", "moe-b2-sqrt-softplus-s-10b-seed1-gb200"], "sqrt-softplus + loss-free bias", ""),
    "A1": (["moe-a1-top-p-s-10b-seed0", "moe-a1-top-p-s-10b-seed1"], "top-p 0.47 (~3.6 experts/token)", ""),
    "A2": (["moe-a2-null-experts-s-10b-seed0-null4", "moe-a2-null-experts-s-10b-seed1-null4"], "4 null experts, top-5", ""),
    "C1": (["moe-c1-expert-choice-s-10b-seed0", "moe-c1-expert-choice-s-10b-seed1-pw0.01"], "expert choice, predictor at eval, pw 0.01", ""),
    "D1": (["moe-d1-default-moe-s-10b-seed0", "moe-d1-default-moe-s-10b-seed1"], "DefaultMoE dense-EMA", ""),
    "D2": (["moe-d2-remoe-s-10b-seed0-gb200", "moe-d2-remoe-s-10b-seed1-gb200"], "ReMoE ReLU, alpha 1.2", "provisional: alpha 1.1 seeds pending"),
    "F1": (["moe-f1-hash-routing-s-10b-seed0-gb200", "moe-f1-hash-routing-s-10b-seed1-gb200"], "hash routing (fixed)", ""),
    "F2": (["moe-f2-frozen-router-s-10b-seed0", "moe-f2-frozen-router-s-10b-seed1"], "frozen random router, std 0.02", "provisional: std 0.1 seeds pending"),
    "O1": (["moe-o1-router-adamw-s-10b-seed0-lr1e-3", "moe-o1-router-adamw-s-10b-seed1-lr1e-3"], "router on AdamW, lr 1e-3", ""),
    "R1": (["moe-r1-erc-loss-s-10b-seed0-gb200", "moe-r1-erc-loss-s-10b-seed1"], "ERC loss", ""),
    "R2": (["moe-r2-autonomy-of-experts-s-10b-seed0", "moe-r2-autonomy-of-experts-s-10b-seed1"], "Autonomy-of-Experts", ""),
    "R3": (["moe-r3-kmeans-router-s-10b-seed0-decay0.9", "moe-r3-kmeans-router-s-10b-seed1-decay0.9"], "k-means router, decay 0.9", ""),
}
# Alternative configurations, measured too
EXTRA = {
    "D2 alpha1.1": ["moe-d2-remoe-s-10b-seed0-alpha1.1-rerun", "moe-d2-remoe-s-10b-seed1-alpha1.1-rerun"],
    "F2 std0.1": ["moe-f2-frozen-router-s-10b-seed0-std0.1", "moe-f2-frozen-router-s-10b-seed1-std0.1"],
    "A2 null8 (old seeds)": ["moe-a2-null-experts-s-10b-seed0-rerun", "moe-a2-null-experts-s-10b-seed1-rerun"],
    "O1 lr3e-3 (old seeds)": ["moe-o1-router-adamw-s-10b-seed0-gb200", "moe-o1-router-adamw-s-10b-seed1-gb200"],
    "R3 decay0.99 (old seeds)": ["moe-r3-kmeans-router-s-10b-seed0", "moe-r3-kmeans-router-s-10b-seed1"],
    "C1 seed1 pw0.1": ["moe-c1-expert-choice-s-10b-seed1"],
    "C1 expert-choice eval": ["moe-c1-expert-choice-s-10b-seed0@ec", "moe-c1-expert-choice-s-10b-seed1-pw0.01@ec"],
}
FIXED = {"F1", "F2"}


def max_vio(load):
    mean = load.mean(-1)
    return (load.max(-1) - mean) / numpy.maximum(mean, 1e-12)


def route_stats(name):
    f = X / "out" / f"{name}.npz"
    if not f.exists():
        return None
    z = numpy.load(f)
    load, tok = z["load"].astype(numpy.float64), z["tokens"]
    B, L, E = load.shape
    g = max_vio(load.sum(0))  # [L]
    nb = B // BATCH_FORWARDS
    chunks = load[: nb * BATCH_FORWARDS].reshape(nb, BATCH_FORWARDS, L, E).sum(1)  # [nb, L, E]
    b = max_vio(chunks).mean(0)  # [L]
    # dead / overloaded experts on the whole subset: share of the mean load
    share = load.sum(0) / load.sum(0).mean(-1, keepdims=True)
    return {
        "tokens": int(tok.sum()),
        "experts_per_token": float(load.sum() / tok.sum() / L),
        "global_per_layer": g.tolist(),
        "global_mean": float(g.mean()),
        "global_worst": float(g.max()),
        "global_worst_layer": int(g.argmax()),
        "batch_per_layer": b.tolist(),
        "batch_mean": float(b.mean()),
        "batch_worst": float(b.max()),
        "min_share": float(share.min()),
        "experts_below_half_mean": int((share < 0.5).sum()),
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for k, i in enumerate(order):
        r[i] = k
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    return float(numpy.corrcoef(ra, rb)[0, 1])


def main():
    Q = json.loads((X / "quality.json").read_text())
    runs, arms = {}, {}
    for label, names in [(k, v[0]) for k, v in ARMS.items()] + list(EXTRA.items()):
        rows = []
        for n in names:
            base = n.split("@")[0]
            q = Q.get(base, {})
            s = q.get("suites")
            r = {
                "arm": label, "run": n, "flock_url": q.get("flock_url"),
                "heldout_loss": q.get("heldout_loss"),
                "suites": s,
                "mean_bpb": mean([s[k] for k in BPB]) if s else None,
                "mean_acc": mean([s[k] for k in ACC]) if s else None,
                "route": route_stats(n),
            }
            runs[n] = r
            rows.append(r)
        ok = [r for r in rows if r["route"] and r["heldout_loss"] is not None]
        def m(f):
            v = [f(r) for r in rows]
            return mean(v) if any(x is not None for x in v) else None
        def spread(f):
            v = [f(r) for r in rows if f(r) is not None]
            return abs(v[0] - v[1]) if len(v) == 2 else None
        arms[label] = {
            "runs": names,
            "config": ARMS[label][1] if label in ARMS else "",
            "note": ARMS[label][2] if label in ARMS else "",
            "complete": len(ok) == len(names),
            "heldout_loss": m(lambda r: r["heldout_loss"]),
            "heldout_spread": spread(lambda r: r["heldout_loss"]),
            "mean_bpb": m(lambda r: r["mean_bpb"]),
            "mean_bpb_spread": spread(lambda r: r["mean_bpb"]),
            "mean_acc": m(lambda r: r["mean_acc"]),
            **{k: m(lambda r, k=k: r["suites"][k] if r["suites"] else None) for k in BPB + ACC},
            **{f"maxvio_{k}": m(lambda r, k=k: r["route"][k] if r["route"] else None)
               for k in ("global_mean", "global_worst", "batch_mean", "batch_worst", "experts_per_token", "min_share")},
            "maxvio_global_mean_spread": spread(lambda r: r["route"]["global_mean"] if r["route"] else None),
            "maxvio_global_worst_spread": spread(lambda r: r["route"]["global_worst"] if r["route"] else None),
        }

    b1 = arms["B1"]
    lines = ["# X5: MaxVio vs held-out loss, Stage 1 10B seeds (step 19073)", ""]
    lines.append("MaxVio on the first 2048 packed rows (8,388,608 tokens) of the held-out set; global = over all of them, batch = mean over 16 chunks of 524,288 tokens; mean/worst over 12 MoE layers.")
    lines.append(f"Held-out loss gaps: z = gap / {SEED_SD} (SE of a difference of two 2-seed means); |z| < 2 is a tie.")
    lines.append("")
    hdr = f"{'arm':26s} {'loss':>7s} {'gap':>8s} {'z':>6s} | {'MV_glob':>7s} {'MV_worst':>8s} {'MV_batch':>8s} {'MVb_wst':>7s} {'k':>5s} {'minshr':>6s} | {'bpb':>7s} {'acc':>6s} | dominates B1?"
    lines.append(hdr)
    order = sorted(arms, key=lambda k: (arms[k]["heldout_loss"] is None, arms[k]["heldout_loss"] or 0))
    for k in order:
        a = arms[k]
        if a["heldout_loss"] is None and a["maxvio_global_mean"] is None:
            lines.append(f"{k:26s} (not yet measured)")
            continue
        gap = a["heldout_loss"] - b1["heldout_loss"] if a["heldout_loss"] is not None else None
        z = gap / SEED_SD if gap is not None else None
        better_bal = a["maxvio_global_mean"] is not None and a["maxvio_global_mean"] < b1["maxvio_global_mean"]
        verdict = ""
        if k != "B1" and gap is not None and a["maxvio_global_mean"] is not None:
            loss_s = "lower loss" if z <= -2 else ("higher loss" if z >= 2 else "loss tie")
            verdict = f"{'better' if better_bal else 'worse'} balance, {loss_s}"
        f = lambda x, p=4: "   -   " if x is None else f"{x:.{p}f}"
        lines.append(
            f"{k:26s} {f(a['heldout_loss'])} {f(gap):>8s} {('%+.1f' % z) if z is not None else '-':>6s} | "
            f"{f(a['maxvio_global_mean'],3):>7s} {f(a['maxvio_global_worst'],3):>8s} {f(a['maxvio_batch_mean'],3):>8s} {f(a['maxvio_batch_worst'],3):>7s} "
            f"{f(a['maxvio_experts_per_token'],2):>5s} {f(a['maxvio_min_share'],2):>6s} | {f(a['mean_bpb'])} {f(a['mean_acc'],3)} | {verdict}"
        )
    lines.append("")
    lines.append("Per run:")
    for n, r in runs.items():
        ro = r["route"]
        lines.append(
            f"  {r['arm']:24s} {n:52s} loss {r['heldout_loss'] if r['heldout_loss'] is None else round(r['heldout_loss'], 5)}"
            f"  MV glob {ro and round(ro['global_mean'], 4)} worst {ro and round(ro['global_worst'], 4)} (L{ro and ro['global_worst_layer']})"
            f" batch {ro and round(ro['batch_mean'], 4)}  k {ro and round(ro['experts_per_token'], 3)}  bpb {r['mean_bpb'] and round(r['mean_bpb'], 4)}"
        )

    # seed noise of MaxVio: pooled SD over the main arms with two measured seeds
    lines.append("")
    lines.append("Seed noise of MaxVio (pooled over the 14 main arms, SD = sqrt(mean(d^2 / 2)), d = seed0 - seed1):")
    for key in ("global_mean", "global_worst", "batch_mean"):
        low = tuple(k for k in ARMS if (arms[k]["maxvio_global_mean"] or 1) >= 0.15) + ("R1",)
        for excl in ((), ("R1",), low):
            ds = []
            for k in ARMS:
                if k in excl:
                    continue
                rs = [runs[n]["route"] for n in arms[k]["runs"]]
                if all(rs) and len(rs) == 2:
                    ds.append(rs[0][key] - rs[1][key])
            sd = math.sqrt(sum(d * d / 2 for d in ds) / len(ds))
            lines.append(f"  {key:13s} {('near B1 (MaxVio<0.15, no R1)' if excl == low else 'without ' + ','.join(excl)) if excl else 'all':30s} pooled seed SD {sd:.4f}  (n arms {len(ds)})")
            if not excl and key == "global_mean":
                maxvio_sd = sd
    for key in ("global_mean", "global_worst", "batch_mean"):
        for k in ARMS:
            if k == "B1" or arms[k]["maxvio_" + key] is None:
                continue
        b = arms["B1"]["maxvio_" + key]
        lines.append(f"  gaps to B1 in MaxVio {key}: " + ", ".join(
            f"{k} {arms[k]['maxvio_' + key] - b:+.3f}" for k in ARMS if k != "B1" and arms[k]["maxvio_" + key] is not None))

    # correlations over the main arms
    def corr(keys, xk, yk):
        pts = [(arms[k][xk], arms[k][yk]) for k in keys if arms[k][xk] is not None and arms[k][yk] is not None]
        if len(pts) < 3:
            return None, len(pts)
        xs, ys = zip(*pts)
        return spearman(list(xs), list(ys)), len(pts)
    lines.append("")
    lines.append("Spearman rank correlation of arm means (positive = worse balance goes with higher loss):")
    learned = [k for k in ARMS if k not in FIXED]
    for name, keys in [("all 14 arms", list(ARMS)), ("12 learned routers (no F1, F2)", learned),
                       ("learned top-k, k=4 fixed (B0 B1 B2 D1 O1 R1 R2 R3)", ["B0", "B1", "B2", "D1", "O1", "R1", "R2", "R3"])]:
        for xk in ("maxvio_global_mean", "maxvio_global_worst", "maxvio_batch_mean"):
            for yk in ("heldout_loss", "mean_bpb"):
                rho, n = corr(keys, xk, yk)
                if rho is not None:
                    lines.append(f"  {name:52s} {xk:20s} vs {yk:13s} rho {rho:+.2f} (n={n})")
    (X / "x5_analysis.txt").write_text("\n".join(lines) + "\n")
    (X / "x5_summary.json").write_text(json.dumps({"arms": arms, "runs": runs}, indent=1))
    print("\n".join(lines))
    svg(arms, runs)


# ---------------------------------------------------------------- figure (hand-written SVG; no matplotlib on the cluster)
COL = {"bal": "#257de0", "tradeoff": "#f47230", "fixed": "#6a4ce2", "b1": "#191919", "extra": "#9c9c9c"}


def svg(arms, runs):
    W, H = 1180, 560
    # (x0, title, y range, x max, arms drawn, arms labelled)
    ZOOM = (0.30, (2.996, 3.024))
    inside = lambda a: a["maxvio_global_mean"] <= ZOOM[0] and ZOOM[1][0] <= a["heldout_loss"] <= ZOOM[1][1]
    panels = [
        (80, "All 14 arms (box = right panel)", (2.99, 3.12), 1.1, list(ARMS), lambda k: k == "B1" or not inside(arms[k])),
        (660, "Zoom: MaxVio <= 0.30, loss within 0.022 nats of B1", ZOOM[1], ZOOM[0], list(ARMS), lambda k: True),
    ]
    pw, ph, top = 470, 420, 70
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="80" y="28" font-size="17" fill="#191919" font-weight="bold">X5: load balance vs held-out loss, Stage 1 10B seeds (step 19073)</text>',
           f'<text x="80" y="48" font-size="12" fill="#666666">x: MaxVio (global over 8.4M held-out tokens, mean of 12 layers; lower = better balanced). y: held-out loss, nats (lower = better). Dots = seeds, ring = 2-seed mean.</text>']
    b1 = arms["B1"]
    for x0, title, (ylo, yhi), xmax, keys, labelled in panels:
        keys = [k for k in keys if arms[k]["heldout_loss"] is not None and arms[k]["maxvio_global_mean"] is not None]
        keys = [k for k in keys if arms[k]["maxvio_global_mean"] <= xmax and ylo <= arms[k]["heldout_loss"] <= yhi]
        X_ = lambda v: x0 + v / xmax * pw
        Y_ = lambda v: top + (yhi - v) / (yhi - ylo) * ph
        out.append(f'<text x="{x0}" y="{top - 8}" font-size="13" fill="#191919" font-weight="bold">{title}</text>')
        # grid
        step = 0.05 if xmax <= 0.4 else 0.2
        v = 0.0
        while v <= xmax + 1e-9:
            out.append(f'<line x1="{X_(v):.1f}" y1="{top}" x2="{X_(v):.1f}" y2="{top + ph}" stroke="#ececec"/>')
            out.append(f'<text x="{X_(v):.1f}" y="{top + ph + 16}" font-size="11" fill="#666666" text-anchor="middle">{v:.2f}</text>')
            v += step
        ystep = 0.02 if yhi - ylo > 0.06 else 0.005
        v = math.ceil(ylo / ystep) * ystep
        while v <= yhi + 1e-9:
            out.append(f'<line x1="{x0}" y1="{Y_(v):.1f}" x2="{x0 + pw}" y2="{Y_(v):.1f}" stroke="#ececec"/>')
            out.append(f'<text x="{x0 - 6}" y="{Y_(v) + 4:.1f}" font-size="11" fill="#666666" text-anchor="end">{v:.3f}</text>')
            v += ystep
        out.append(f'<rect x="{x0}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#bbbbbb"/>')
        out.append(f'<text x="{x0 + pw / 2}" y="{top + ph + 34}" font-size="12" fill="#191919" text-anchor="middle">MaxVio, global, mean over layers</text>')
        out.append(f'<text x="{x0 - 52}" y="{top + ph / 2}" font-size="12" fill="#191919" text-anchor="middle" transform="rotate(-90 {x0 - 52} {top + ph / 2})">held-out loss (nats)</text>')
        # B1 reference lines and +-2 SE band (z = 2 -> 0.003 nats)
        by, bx = b1["heldout_loss"], b1["maxvio_global_mean"]
        out.append(f'<rect x="{x0}" y="{Y_(by + 2 * SEED_SD):.1f}" width="{pw}" height="{Y_(by - 2 * SEED_SD) - Y_(by + 2 * SEED_SD):.1f}" fill="#191919" fill-opacity="0.06"/>')
        out.append(f'<line x1="{x0}" y1="{Y_(by):.1f}" x2="{x0 + pw}" y2="{Y_(by):.1f}" stroke="#191919" stroke-dasharray="4 3" stroke-width="1"/>')
        out.append(f'<line x1="{X_(bx):.1f}" y1="{top}" x2="{X_(bx):.1f}" y2="{top + ph}" stroke="#191919" stroke-dasharray="4 3" stroke-width="1"/>')
        for k in keys:
            a = arms[k]
            if k == "B1":
                c = COL["b1"]
            elif k in FIXED:
                c = COL["fixed"]
            elif a["maxvio_global_mean"] < bx:
                c = COL["bal"]
            else:
                c = COL["tradeoff"]
            pts = [(runs[n]["route"]["global_mean"], runs[n]["heldout_loss"]) for n in a["runs"] if runs[n]["route"] and runs[n]["heldout_loss"] is not None]
            if len(pts) == 2:
                out.append(f'<line x1="{X_(pts[0][0]):.1f}" y1="{Y_(pts[0][1]):.1f}" x2="{X_(pts[1][0]):.1f}" y2="{Y_(pts[1][1]):.1f}" stroke="{c}" stroke-width="1.5" stroke-opacity="0.6"/>')
            for px, py in pts:
                out.append(f'<circle cx="{X_(px):.1f}" cy="{Y_(py):.1f}" r="3.5" fill="{c}" stroke="#ffffff" stroke-width="1"><title>{k} seed: MaxVio {px:.3f}, loss {py:.4f}</title></circle>')
            mx, my = a["maxvio_global_mean"], a["heldout_loss"]
            out.append(f'<circle cx="{X_(mx):.1f}" cy="{Y_(my):.1f}" r="7" fill="none" stroke="{c}" stroke-width="2"><title>{k}: MaxVio {mx:.3f}, loss {my:.4f}</title></circle>')
            if not labelled(k):
                continue
            lab = k + ("*" if a["note"] else "")
            dx, anchor = 10, "start"
            out.append(f'<text x="{X_(mx) + dx:.1f}" y="{Y_(my) - 8:.1f}" font-size="12" fill="#191919" text-anchor="{anchor}">{lab}</text>')
    # zoom box on the left panel
    x0, (ylo, yhi), xmax = 80, (2.99, 3.12), 1.1
    bx0, bx1 = x0, x0 + ZOOM[0] / xmax * pw
    by0, by1 = top + (yhi - ZOOM[1][1]) / (yhi - ylo) * ph, top + (yhi - ZOOM[1][0]) / (yhi - ylo) * ph
    out.append(f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bx1 - bx0:.1f}" height="{by1 - by0:.1f}" fill="none" stroke="#666666" stroke-dasharray="2 2"/>')
    # legend
    ly = H - 22
    items = [("b1", "B1 (reference; dashed lines, grey band = B1 ± 2 SE = ±0.003 nats)"), ("bal", "learned, better balanced than B1"),
             ("tradeoff", "learned, worse balanced than B1"), ("fixed", "fixed routing (F1 hash, F2 frozen)")]
    lx = 70
    for key, text in items:
        out.append(f'<circle cx="{lx}" cy="{ly}" r="5" fill="{COL[key]}"/>')
        out.append(f'<text x="{lx + 10}" y="{ly + 4}" font-size="11" fill="#191919">{text}</text>')
        lx += 22 + 6.0 * len(text)
    out.append(f'<text x="{W - 20}" y="{ly + 4}" font-size="11" fill="#666666" text-anchor="end">* provisional (D2 α 1.2, F2 std 0.02)</text>')
    out.append("</svg>")
    (X / "frontier.svg").write_text("\n".join(out))


if __name__ == "__main__":
    main()
