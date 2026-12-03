"""X5: per-run quality numbers of the Stage 1 10B seed runs -> quality.json.

Held-out loss from analyses/heldout/out/heldout/<run>.json; the standalone bpb and accuracy suites
from each experiment's results.json (the first suites dict under the run that is not an in-loop
eval and not C1's expert-choice eval). Login-node safe: reads JSON only."""
import json, sys
from pathlib import Path

S1 = Path("/work/u9216411/acd115198/lab8-stage1")
HO = S1 / "analyses/heldout/out/heldout"
SUITES = ["base_easy:qa_bpb", "basic_skills:bpb", "mmlu:bpb", "base_easy:qa_rc", "basic_skills", "mmlu"]


def suites_of(run):
    def walk(o, path):
        if isinstance(o, dict):
            if set(SUITES[:3]) <= set(o):
                yield path, o
            for k, v in o.items():
                yield from walk(v, path + "/" + k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from walk(v, path + f"[{i}]")
    for path, o in walk(run, ""):
        if any(t in path for t in ("in_loop", "inloop", "expert_choice")):
            continue
        return path, {k: o.get(k) for k in SUITES}
    return None, None


MANIFEST = {e["name"]: e for e in json.loads((S1 / "analyses/heldout/manifest.json").read_text())}


def suites_from_checkpoint(name):
    e = MANIFEST.get(name)
    if not e:
        return None, None
    for d in sorted(Path(e["checkpoint"]).parent.glob("eval-step19073-*")):
        r = d / "results.json"
        if "expert_choice" in d.name or not r.exists():
            continue
        scores = {s["suite"]: s["score"] for s in json.loads(r.read_text())["suites"]}
        if all(k in scores for k in SUITES):
            return str(r), {k: scores[k] for k in SUITES}
    return None, None


out = {}
for code in "a1 a2 b0 b1 b2 c1 d1 d2 f1 f2 o1 r1 r2 r3".split():
    d = json.loads((S1 / code / "results.json").read_text())
    for run in d["runs"]:
        name = run.get("run_name") or run.get("name") or run.get("run")
        if not name or "-10b-" not in name:
            continue
        path, s = suites_of(run)
        if s is None:
            path, s = suites_from_checkpoint(name)
        ho = HO / f"{name}.json"
        h = json.loads(ho.read_text()) if ho.exists() else None
        out[name] = {
            "code": code,
            "flock_url": run.get("flock_url") or f"https://flock.cerulean.works/cerulean-labs/lab8/runs/{name}",
            "suites": s, "suites_path": path,
            "heldout_loss": h["loss"] if h else None,
        }
# tuned seeds that results.json does not list yet (A2 null4, R3 decay0.9, D2 alpha1.1, F2 std0.1)
for name, e in MANIFEST.items():
    if e["kind"] == "tuning" or name in out:
        continue
    path, s = suites_from_checkpoint(name)
    ho = HO / f"{name}.json"
    out[name] = {
        "code": e["code"],
        "flock_url": f"https://flock.cerulean.works/cerulean-labs/lab8/runs/{name}",
        "suites": s, "suites_path": path,
        "heldout_loss": json.loads(ho.read_text())["loss"] if ho.exists() else None,
    }
json.dump(out, sys.stdout, indent=1)
