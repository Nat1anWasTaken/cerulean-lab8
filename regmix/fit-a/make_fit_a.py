"""Writes regmix/fit-a/{fit,fit-code5,top20}.json and prints LightGBM-predicted macro."""
import sys, json, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from src.regmix import results, fit, sample
from src.regmix.sample import SOURCES
mix = fit.read_mixtures([Path("regmix/mixtures-a/mixtures.csv")])
found = results.load(Path("logs"), ["regmix-150m-1b-*"])
names = [n for n in mix if "regmix-150m-1b-"+n in found]
T = sorted(found["regmix-150m-1b-"+names[0]][1])
X = np.stack([mix[n] for n in names]); Y = np.array([[found["regmix-150m-1b-"+n][1][t] for t in T] for n in names])
M = Y.mean(1)
models = fit.fit_all("lightgbm", X, Y)
opts = dict(temperature=0.5, min_strength=0.1, max_strength=5.0, minimum=2e-4, final_tokens=100e9, epochs=1.0, available=None)
cand, _ = sample.sample(1_000_000, np.random.default_rng(42), **opts)
pm = fit.predict_all(models, cand).mean(1)
chosen = cand[np.argsort(pm)[:100]].mean(0); chosen /= chosen.sum()
sc = SOURCES.index("starcoder")
code5 = chosen.copy(); rest = 1 - chosen[sc]; code5 *= (1 - 0.05) / rest; code5[sc] = 0.05
top20 = X[np.argsort(M)[:20]].mean(0); top20 /= top20.sum()
out = Path("regmix/fit-a"); out.mkdir(exist_ok=False)
mixes = {"fit": chosen, "fit-code5": code5, "top20": top20}
for n, w in mixes.items():
    (out / f"{n}.json").write_text(json.dumps({s: float(x) for s, x in zip(SOURCES, w) if x > 0}, indent=1))
allm = {"olmo": sample.prior(1.0), **mixes}
P = fit.predict_all(models, np.stack(list(allm.values())))
print(f"{'mixture':10s} " + " ".join(f"{t[:10]:>10s}" for t in T) + "      macro")
for (n, _), p in zip(allm.items(), P):
    print(f"{n:10s} " + " ".join(f"{v:10.4f}" for v in p) + f"  {p.mean():9.4f}")
print(f"\n{'source':30s} " + " ".join(f"{n:>9s}" for n in allm))
for j, s in enumerate(SOURCES):
    print(f"{s:30s} " + " ".join(f"{w[j]:9.2%}" for w in allm.values()))
