import sys, csv, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from scipy.stats import spearmanr
from src.regmix import results, fit
from src.regmix.sample import SOURCES
mix = fit.read_mixtures([Path("regmix/mixtures-a/mixtures.csv")])
found = results.load(Path("logs"), ["regmix-150m-1b-*"])
names = [n for n in mix if "regmix-150m-1b-"+n in found]
T = sorted(found["regmix-150m-1b-"+names[0]][1])
X = np.stack([mix[n] for n in names]); Y = np.array([[found["regmix-150m-1b-"+n][1][t] for t in T] for n in names])
M = Y.mean(1)
P = fit.cross_validate("lightgbm", X, Y).mean(1)
o = np.argsort(M)
for k in (25, 50, 100, 200):
    idx = o[:k]; print(f"true top-{k}: spearman {spearmanr(P[idx], M[idx]).statistic:.3f}  true range {M[idx].min():.4f}-{M[idx].max():.4f}  oof MAE {np.abs(P[idx]-M[idx]).mean():.4f}")
po = np.argsort(P)[:20]; print("true macro of OOF-predicted top-20: mean %.4f, best %.4f; true top-20 mean %.4f" % (M[po].mean(), M[po].min(), M[o[:20]].mean()))
print("overall oof MAE %.4f" % np.abs(P-M).mean())
st = {r["name"]: float(r["strength"]) for r in csv.DictReader(open("regmix/mixtures-a/mixtures.csv")) if r["strength"]}
S = np.array([st.get(n, np.nan) for n in names]); nz = (X > 0).sum(1)
for v in sorted(set(S[~np.isnan(S)])): m = S == v; print(f"strength {v:.3f} n={m.sum():3d} nonzero src {nz[m].mean():4.1f} median {np.median(M[m]):.4f} best {M[m].min():.4f}")
ci = T.index("dolma_100_programing_languages"); sc = SOURCES.index("starcoder")
print("code BPB vs starcoder weight bins:")
for lo, hi in [(0,.001),(.001,.02),(.02,.05),(.05,.1),(.1,.2),(.2,1)]:
    m = (X[:,sc] >= lo) & (X[:,sc] < hi); print(f"  starcoder [{lo},{hi}) n={m.sum():3d} code BPB median {np.median(Y[m,ci]):.3f}  macro median {np.median(M[m]):.4f} best {M[m].min():.4f}")
