import sys, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from scipy.stats import spearmanr
from src.regmix import results, fit
from src.regmix.sample import SOURCES, prior
mix = fit.read_mixtures([Path("regmix/mixtures-a/mixtures.csv")])
found = results.load(Path("logs"), ["regmix-150m-1b-*"])
print(len(found), "runs;", sorted(found)[:3], sorted(found)[-6:])
names = [n for n in mix if "regmix-150m-1b-"+n in found]
T = sorted(found["regmix-150m-1b-"+names[0]][1])
X = np.stack([mix[n] for n in names]); Y = np.array([[found["regmix-150m-1b-"+n][1][t] for t in T] for n in names])
M = Y.mean(1)
print("targets", T)
print("macro: min %.4f med %.4f max %.4f sd %.4f" % (M.min(), np.median(M), M.max(), M.std()))
print("per-source sd:", dict(zip(T, Y.std(0).round(4))))
# seed runs
for n in ["m000","m001","m002"]:
    rs = [r for r in found if r.startswith("regmix-150m-1b-"+n)]
    print(n, [(r, round(results.macro(found[r][1]),4)) for r in rs])
# source-target correlation matrix
C = np.corrcoef(Y.T); print("inter-target corr min %.3f" % C.min())
for i,t in enumerate(T): print(f"{t:35s}", " ".join(f"{c:5.2f}" for c in C[i]))
print("\nSpearman(weight, macro) per source (neg = more is better)")
for j,s in enumerate(SOURCES):
    r = spearmanr(X[:,j], M).statistic; print(f"{s:30s} {r:6.3f}  mean w {X[:,j].mean():.3f}")
o = np.argsort(M)
print("\ntop 10 mixtures:")
for k in o[:10]:
    top = sorted(zip(SOURCES, X[k]), key=lambda z:-z[1])[:5]
    print(names[k], round(M[k],4), [(s, round(w,3)) for s,w in top])
print("mean of top 20 vs all, vs olmo:")
olmo = prior(1.0); t20 = X[o[:20]].mean(0)
for j,s in enumerate(SOURCES): print(f"{s:30s} top20 {t20[j]:.3f} all {X[:,j].mean():.3f} olmo {olmo[j]:.3f}")
# strength effect
st = {}
import csv
for r in csv.DictReader(open("regmix/mixtures-a/mixtures.csv")):
    if r["strength"]: st[r["name"]] = float(r["strength"])
S = np.array([st[n] for n in names])
for v in sorted(set(S)): print(f"strength {v:.3f}: n={int((S==v).sum())} median macro {np.median(M[S==v]):.4f} min {M[S==v].min():.4f}")
