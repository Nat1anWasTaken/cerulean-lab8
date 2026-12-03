"""X3: oracle-gap metrics split by the token's own expert count k_t (dynamic-k routers)."""
import json, sys
from pathlib import Path
import numpy
out = Path(sys.argv[1]); groups = json.loads(Path(sys.argv[2]).read_text())
for code in ["b1", "a1", "a2", "c1", "d2"]:
    for name in groups[code]:
        z = numpy.load(out / f"{name}.npz"); meta = json.loads((out / f"{name}.json").read_text())
        loss, k = z["loss"], z["k"]; mr = meta["m_rand"]
        l0 = loss[..., 0]; R = loss[..., 1:1 + mr]; S = loss[..., 1 + mr:]
        alt = numpy.concatenate([R, S], -1)
        line = f"{name:45s}"
        for kk in range(0, 9):
            m = k == kk
            if m.mean() < 0.005: continue
            if kk == 0:
                line += f" k=0 {100*m.mean():4.1f}% |"; continue
            gap = numpy.maximum(0, l0 - alt.min(-1))[m].mean()
            br = (R < l0[..., None]).mean(-1)[m].mean(); bs = (S < l0[..., None]).mean(-1)[m].mean()
            line += f" k={kk} {100*m.mean():4.1f}% gap {gap:.3f} bR {br:.3f} bS {bs:.3f} |"
        print(line)
