"""
X4 analysis: where do the dynamic-k routers (A1 top-p, A2 null experts, C1 expert choice, D2
ReLU) spend their experts? Reads route_counts.py outputs and the held-out set, writes a text
report and a JSON of every number.

    python analyze.py --out-dir <x4>/out --data <heldout>/data/heldout.npz --report report.txt

Token t's count c[t, l] is the number of real experts layer l runs on t; the model's prediction
of token t+1 is made at t, so c[t] is paired with B1 seed0's next-token entropy H[t] (and loss)
at the same position. Features per token:
  - log10 unigram frequency of token t over the whole held-out set (41.8M tokens),
  - position of t in its document (from the document start, not the packed row),
  - H[t] under B1 seed0 (the reference model), and its next-token loss,
  - source (the recipe component the document came from).
Tokens of the last, partly scored document are dropped; so are BOS tokens (position 0, where
every router sees the same input), reported separately.
"""

import argparse
import json
from pathlib import Path

import numpy
from scipy.stats import rankdata

ARMS = {
    # arm: (label, [run keys]) ; run keys are route_counts output names
    "b1": ("B1 fixed k=4", ["b1-seed0", "b1-seed1"]),
    "a1": ("A1 top-p 0.47", ["a1-seed0", "a1-seed1"]),
    "a2": ("A2 null n=4", ["a2-seed0-null4", "a2-seed1-null4"]),
    "c1": ("C1 EC predictor", ["c1-seed0", "c1-seed1"]),
    "c1ec": ("C1 EC (expert choice)", ["c1-seed0-ec", "c1-seed1-ec"]),
    "d2": ("D2 ReMoE a1.2 (prov.)", ["d2-seed0-a1.2", "d2-seed1-a1.2"]),
}


def spearman(x: numpy.ndarray, y: numpy.ndarray) -> float:
    if numpy.std(x) == 0 or numpy.std(y) == 0:
        return float("nan")
    return float(numpy.corrcoef(rankdata(x), rankdata(y))[0, 1])


def pearson(x, y) -> float:
    if numpy.std(x) == 0 or numpy.std(y) == 0:
        return float("nan")
    return float(numpy.corrcoef(x, y)[0, 1])


def binned(values, keys, edges, labels):
    idx = numpy.digitize(keys, edges)
    return {labels[i]: (float(values[idx == i].mean()) if (idx == i).any() else float("nan")) for i in range(len(labels))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--json", required=True)
    p.add_argument("--sample", type=int, default=2_000_000, help="tokens for rank correlations")
    p.add_argument("--extra", nargs="*", default=[], help="arm=label:run1,run2 to add/replace")
    args = p.parse_args()
    for e in args.extra:
        key, rest = e.split("=", 1)
        label, runs = rest.split(":", 1)
        ARMS[key] = (label, runs.split(","))
    out = Path(args.out_dir)
    lines: list[str] = []
    res: dict = {}

    def say(s=""):
        lines.append(s)
        print(s, flush=True)

    z = numpy.load(args.data)
    tokens, lengths, sources = z["tokens"], z["lengths"], z["sources"]
    names = [str(s) for s in z["source_names"]]
    ref = numpy.load(out / "b1-seed0.npz")
    T = ref["counts"].shape[0]
    L = ref["counts"].shape[1]
    starts = numpy.concatenate([[0], numpy.cumsum(lengths)[:-1]])
    doc = numpy.repeat(numpy.arange(lengths.size), lengths)[:T]
    full_docs = int(numpy.searchsorted(starts + lengths, T, side="right"))  # docs ending <= T
    keep_doc = doc < full_docs
    tok = tokens[:T].astype(numpy.int64)
    pos = numpy.arange(T) - starts[doc]
    src = sources[doc]
    vocab_counts = numpy.bincount(tokens.astype(numpy.int64), minlength=int(tokens.max()) + 1)
    logfreq = numpy.log10(vocab_counts[tok] / tokens.size)
    ent = ref["entropy"]
    loss_ref = ref["loss"]
    bos = pos == 0
    has_target = ~numpy.isnan(loss_ref)
    # tokens analysed: whole documents, not BOS, with a next-token target (so entropy is the
    # model's real prediction; drops each document's EOS and the last token of each packed row)
    m = keep_doc & ~bos & has_target
    say(f"# X4 per-token expert counts on the held-out set")
    say(f"tokens scored {T:,} ({T // 4096} rows of 4096), whole documents {full_docs:,}, analysed tokens {int(m.sum()):,} "
        f"(excl. BOS, tokens without next-token target, partial last doc)")
    res["tokens"] = {"scored": int(T), "documents": full_docs, "analysed": int(m.sum())}
    src_tokens = {names[i]: int(((src == i) & m).sum()) for i in range(len(names))}
    say("tokens per source: " + ", ".join(f"{k}={v:,}" for k, v in sorted(src_tokens.items(), key=lambda kv: -kv[1]) if v))
    res["source_tokens"] = src_tokens

    rng = numpy.random.default_rng(0)
    idx_all = numpy.flatnonzero(m)
    samp = numpy.sort(rng.choice(idx_all, size=min(args.sample, idx_all.size), replace=False))

    feats = {
        "log10 freq": logfreq,
        "log2(1+pos)": numpy.log2(1 + pos),
        "B1 entropy": ent,
        "B1 loss": loss_ref,
    }
    say("")
    say("feature correlations among themselves (Spearman, sample): " + ", ".join(
        f"{a}~{b}={spearman(feats[a][samp], feats[b][samp]):+.2f}"
        for i, a in enumerate(feats) for b in list(feats)[i + 1:]))

    # bins
    ent_q = numpy.quantile(ent[m], numpy.linspace(0, 1, 11)[1:-1])
    freq_q = numpy.quantile(logfreq[m], numpy.linspace(0, 1, 11)[1:-1])
    pos_edges = numpy.array([1, 2, 4, 16, 64, 256, 1024, 4096])
    pos_labels = ["0", "1", "2-3", "4-15", "16-63", "64-255", "256-1023", "1024-4095", ">=4096"]

    data = {}
    for arm, (label, runs) in ARMS.items():
        for r in runs:
            f = out / f"{r}.npz"
            if not f.exists():
                say(f"MISSING {r}")
                continue
            zz = numpy.load(f)
            data[r] = {"counts": zz["counts"], "loss": zz["loss"]}

    say("")
    say("## Mean real experts per token (analysed tokens), per seed; BOS separately; per-layer range")
    res["runs"] = {}
    for arm, (label, runs) in ARMS.items():
        for r in runs:
            if r not in data:
                continue
            c = data[r]["counts"]
            cm = c.mean(1)
            per_layer = c[m].mean(0)
            frac0 = float((c[m] == 0).mean())
            hist = numpy.bincount(c[m].reshape(-1), minlength=17)[:17] / c[m].size
            d = {
                "arm": arm,
                "mean": float(cm[m].mean()),
                "sd_token_mean": float(cm[m].std()),
                "sd_token_layer": float(c[m].std()),
                "bos_mean": float(cm[bos & keep_doc].mean()),
                "per_layer": [float(x) for x in per_layer],
                "frac_zero_experts": frac0,
                "hist": [float(x) for x in hist],
                "own_loss": float(numpy.nanmean(data[r]["loss"][m])),
            }
            res["runs"][r] = d
            say(f"{r:16s} mean {d['mean']:.3f}  token-SD(mean over layers) {d['sd_token_mean']:.3f}  SD(token,layer) {d['sd_token_layer']:.3f}  "
                f"zero-expert (token,layer) {frac0:.3%}  BOS {d['bos_mean']:.2f}  layers {per_layer.min():.2f}-{per_layer.max():.2f}")
            say(f"{'':16s} per layer: " + " ".join(f"{x:.2f}" for x in per_layer))
            say(f"{'':16s} hist k=0..10: " + " ".join(f"{x:.3f}" for x in hist[:11]))

    say("")
    say("## Correlation of per-token expert count (mean over layers) with features (Spearman, 2M-token sample)")
    say("also a joint OLS on standardized features: coefficient = change in experts/token per 1 SD of the feature, others fixed")
    say(f"{'run':16s} " + " ".join(f"{k:>12s}" for k in feats) + " | OLS: " + " ".join(f"{k:>12s}" for k in feats) + "  R2   own-loss rho")
    res["corr"] = {}
    X = numpy.stack([feats[k][samp] for k in feats], 1)
    Xs = (X - X.mean(0)) / X.std(0)
    Xs1 = numpy.concatenate([Xs, numpy.ones((Xs.shape[0], 1))], 1)
    for r in data:
        y = data[r]["counts"][samp].mean(1).astype(numpy.float64)
        rho = {k: spearman(y, feats[k][samp]) for k in feats}
        if y.std() > 0:
            beta, *_ = numpy.linalg.lstsq(Xs1, y, rcond=None)
            r2 = 1 - ((Xs1 @ beta - y) ** 2).mean() / y.var()
        else:
            beta, r2 = numpy.full(len(feats) + 1, numpy.nan), float("nan")
        own = spearman(y, data[r]["loss"][samp])
        res["corr"][r] = {"spearman": rho, "ols": {k: float(b) for k, b in zip(feats, beta)}, "r2": float(r2), "own_loss_spearman": own}
        say(f"{r:16s} " + " ".join(f"{rho[k]:+12.3f}" for k in feats) + " |       " + " ".join(f"{b:+12.3f}" for b in beta[:-1]) + f"  {r2:.3f}  {own:+.3f}")

    say("")
    say("## Per-layer Spearman of the count with B1 entropy / log10 freq (seed0 | seed1)")
    res["per_layer_corr"] = {}
    for arm, (label, runs) in ARMS.items():
        if arm == "b1":
            continue
        rows = {}
        for r in runs:
            if r not in data:
                continue
            c = data[r]["counts"][samp]
            rows[r] = {
                "entropy": [spearman(c[:, l], ent[samp]) for l in range(L)],
                "freq": [spearman(c[:, l], logfreq[samp]) for l in range(L)],
                "pos": [spearman(c[:, l], numpy.log2(1 + pos[samp])) for l in range(L)],
            }
        res["per_layer_corr"][arm] = rows
        for feat in ["entropy", "freq", "pos"]:
            say(f"{arm:5s} {feat:8s} " + " ".join(
                "/".join(f"{rows[r][feat][l]:+.2f}" for r in rows) for l in range(L)))

    say("")
    say("## Mean experts/token by B1-entropy decile (D1 = lowest entropy)")
    res["by_entropy"] = {}
    dec_labels = [f"D{i+1}" for i in range(10)]
    say(f"{'run':16s} " + " ".join(f"{x:>6s}" for x in dec_labels) + "   top10%/bottom10%  share of expert compute in top-entropy decile")
    for r in data:
        cm = data[r]["counts"].mean(1)
        b = binned(cm[m], ent[m], ent_q, dec_labels)
        tot = cm[m].sum()
        share = float(cm[m][ent[m] > ent_q[-1]].sum() / tot)
        res["by_entropy"][r] = {"bins": b, "top_decile_share": share}
        say(f"{r:16s} " + " ".join(f"{b[k]:6.2f}" for k in dec_labels) + f"   {b['D10']/b['D1']:.2f}   {share:.3f}")
    say("entropy decile edges (nats): " + " ".join(f"{x:.2f}" for x in ent_q))

    say("")
    say("## Mean experts/token by token-frequency decile (D1 = rarest)")
    res["by_freq"] = {}
    for r in data:
        cm = data[r]["counts"].mean(1)
        b = binned(cm[m], logfreq[m], freq_q, dec_labels)
        res["by_freq"][r] = b
        say(f"{r:16s} " + " ".join(f"{b[k]:6.2f}" for k in dec_labels) + f"   {b['D10']/b['D1']:.2f}")

    say("")
    say("## Mean experts/token by position in document (position 0 = BOS, shown for reference)")
    res["by_pos"] = {}
    say(f"{'run':16s} " + " ".join(f"{x:>9s}" for x in pos_labels))
    mpos = keep_doc & has_target
    for r in data:
        cm = data[r]["counts"].mean(1)
        b = binned(cm[mpos], pos[mpos], pos_edges, pos_labels)
        res["by_pos"][r] = b
        say(f"{r:16s} " + " ".join(f"{b[k]:9.2f}" for k in pos_labels))

    say("")
    say("## Mean experts/token by source (sources with >= 20k analysed tokens), and B1 seed0 mean entropy")
    big = [i for i in range(len(names)) if src_tokens[names[i]] >= 20000]
    big.sort(key=lambda i: -src_tokens[names[i]])
    res["by_source"] = {}
    short = {i: names[i][:14] for i in big}
    say(f"{'run':16s} " + " ".join(f"{short[i]:>14s}" for i in big))
    say(f"{'B1 entropy':16s} " + " ".join(f"{ent[m & (src == i)].mean():14.2f}" for i in big))
    say(f"{'B1 loss':16s} " + " ".join(f"{loss_ref[m & (src == i)].mean():14.2f}" for i in big))
    for r in data:
        cm = data[r]["counts"].mean(1)
        b = {names[i]: float(cm[m & (src == i)].mean()) for i in big}
        res["by_source"][r] = b
        say(f"{r:16s} " + " ".join(f"{b[names[i]]:14.2f}" for i in big))
    # does the source effect survive controlling for entropy? residual after entropy-decile means
    say("")
    say("source effect net of entropy: mean of (count - mean count of the token's B1-entropy decile), per source")
    res["by_source_resid"] = {}
    for r in data:
        cm = data[r]["counts"].mean(1)
        dbin = numpy.digitize(ent, ent_q)
        means = numpy.array([cm[m & (dbin == i)].mean() if (m & (dbin == i)).any() else 0 for i in range(10)])
        resid = cm - means[dbin]
        b = {names[i]: float(resid[m & (src == i)].mean()) for i in big}
        res["by_source_resid"][r] = b
        say(f"{r:16s} " + " ".join(f"{b[names[i]]:+14.2f}" for i in big))

    say("")
    say("## Do seeds / arms agree on which tokens get more experts? Pearson of per-token mean count (sample)")
    keys = [r for r in data if not r.startswith("b1")]
    res["agreement"] = {}
    say(f"{'':16s} " + " ".join(f"{k[:10]:>10s}" for k in keys))
    for a in keys:
        ya = data[a]["counts"][samp].mean(1)
        row = {}
        for b_ in keys:
            row[b_] = pearson(ya, data[b_]["counts"][samp].mean(1))
        res["agreement"][a] = row
        say(f"{a:16s} " + " ".join(f"{row[b_]:+10.2f}" for b_ in keys))

    say("")
    say("## Top/bottom token types by mean count (types with >= 2000 occurrences), seed0 and seed1 mean")
    res["token_types"] = {}
    try:
        from src.tokenizer import load_tokenizer  # noqa

        tokzr = load_tokenizer("meta-llama/Llama-3.2-1B")
        decode = lambda i: repr(tokzr.decode([int(i)]))
    except Exception as e:  # noqa
        say(f"(tokenizer unavailable: {e}; showing ids)")
        decode = lambda i: str(int(i))
    occ = numpy.bincount(tok[m], minlength=vocab_counts.size)
    common = numpy.flatnonzero(occ >= 2000)
    for arm, (label, runs) in ARMS.items():
        if arm == "b1" or not all(r in data for r in runs):
            continue
        per = []
        for r in runs:
            cm = data[r]["counts"].mean(1)
            s = numpy.bincount(tok[m], weights=cm[m], minlength=vocab_counts.size)
            per.append(s[common] / occ[common])
        mean_ = numpy.mean(per, 0)
        rho = pearson(per[0], per[1])
        order = numpy.argsort(mean_)
        top = [(decode(common[i]), float(mean_[i]), float(per[0][i]), float(per[1][i])) for i in order[::-1][:12]]
        bot = [(decode(common[i]), float(mean_[i]), float(per[0][i]), float(per[1][i])) for i in order[:12]]
        res["token_types"][arm] = {"seed_pearson_over_types": rho, "n_types": int(common.size), "top": top, "bottom": bot}
        say(f"{arm}: {common.size} types, seed0-vs-seed1 Pearson over type means {rho:+.2f}")
        say("   most:  " + ", ".join(f"{t} {v:.2f}" for t, v, _, _ in top))
        say("   least: " + ", ".join(f"{t} {v:.2f}" for t, v, _, _ in bot))

    Path(args.report).write_text("\n".join(lines) + "\n")
    Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
