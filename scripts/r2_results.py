"""
Collect R2's (Autonomy-of-Experts) Stage 1 results into the hand-off file for the
analysis agents, /work/u9216411/acd115198/lab8-stage1/r2/results.json:

    uv run python scripts/r2_results.py

Reads each run's final in-loop evals and method metrics from its training log
(logs/<run>-<job>.out) and the standalone eval's results.json under
checkpoints/<run>/eval-step<N>-*/. Plain file parsing, fine on the login node.
"""

import glob
import json
import re
from pathlib import Path

ROOT = Path("/work/u9216411/acd115198/lab8-stage1/r2")
CHECKPOINTS = ROOT / "checkpoints"
FLOCK = "https://flock.cerulean.works/cerulean-labs/lab8/runs/"
TRAIN_COMMIT = "83fb39f"
EVAL_COMMIT = "7d224ae"
BPB = ["base_easy:qa_bpb", "basic_skills:bpb", "mmlu:bpb"]
ACC = ["base_easy:qa_rc", "basic_skills", "mmlu"]
GB200 = {"hardware": "GB200", "gpus": 4, "micro_batch_size": 32}
H200 = {"hardware": "H200", "gpus": 8, "micro_batch_size": 16}

# run name, kind, rank, seed, training job id, final step, hardware, eval run name
RUNS = [
    ("moe-r2-autonomy-of-experts-s-2.5b-rank64", "tuning", 64, 42, 946246, 4768, GB200),
    ("moe-r2-autonomy-of-experts-s-2.5b-rank128", "tuning", 128, 42, 946269, 4768, GB200),
    ("moe-r2-autonomy-of-experts-s-2.5b-rank256", "tuning", 256, 42, 948886, 4768, H200),
    ("moe-r2-autonomy-of-experts-s-10b-seed0", "seed", 128, 0, 948811, 19073, H200),
    ("moe-r2-autonomy-of-experts-s-10b-seed1", "seed", 128, 1, 948859, 19073, H200),
]
# The layer-0 collapse fix (src/aoe.py bias_on / aux_loss_coef), a separate configuration.
# run name, kind, router options, seed, job, final step, hardware, training commit,
# passed the 2.5B collapse check
FIX_LOGS = ROOT / "logs"
FIX_CHECK = ROOT / "fix-check"
FIXED_RUNS = [
    ("moe-r2-autonomy-of-experts-s-2.5b-logitbias-br1e-3", "fix-check",
     {"bias_on": "logits", "bias_rate": 1e-3}, 42, 959414, 4768, GB200, "bb0bdfe"),
    ("moe-r2-autonomy-of-experts-s-2.5b-logitbias-br1e-2", "fix-check",
     {"bias_on": "logits", "bias_rate": 1e-2}, 42, 959413, 4768, GB200, "bb0bdfe"),
    ("moe-r2-autonomy-of-experts-s-2.5b-aux1e-2", "fix-check",
     {"bias_on": "logits", "bias_rate": 0.0, "aux_loss_coef": 1e-2}, 42, 959567, 4768,
     GB200, "e569244"),
    ("moe-r2-autonomy-of-experts-s-2.5b-logitbias-br1e-3-aux1e-2", "fix-check",
     {"bias_on": "logits", "bias_rate": 1e-3, "aux_loss_coef": 1e-2}, 42, 959568, 4768,
     GB200, "e569244"),
    ("moe-r2-autonomy-of-experts-s-2.5b-logitbias-br1e-3-aux1e-1", "fix-check",
     {"bias_on": "logits", "bias_rate": 1e-3, "aux_loss_coef": 1e-1}, 42, 959569, 4768,
     GB200, "e569244"),
    ("moe-r2-autonomy-of-experts-s-10b-seed0-aux1e-2", "seed",
     {"bias_on": "logits", "bias_rate": 0.0, "aux_loss_coef": 1e-2}, 0, 959838, 19073,
     GB200, "e569244"),
    ("moe-r2-autonomy-of-experts-s-10b-seed1-aux1e-2", "seed",
     {"bias_on": "logits", "bias_rate": 0.0, "aux_loss_coef": 1e-2}, 1, 959840, 19073,
     GB200, "e569244"),
]

# Flock eval-run links, filled in once `flock eval log` succeeds (it returned 500s)
EVAL_RUN_URLS: dict[str, str] = json.loads(
    (ROOT / "eval-run-urls.json").read_text()
) if (ROOT / "eval-run-urls.json").exists() else {}


def log_lines(run: str, job: int) -> list[str]:
    path = Path(f"logs/{run}-{job}.out")
    if not path.exists():
        path = FIX_LOGS / f"{run}-{job}.out"
    return path.read_text(errors="replace").splitlines() if path.exists() else []


def metrics(line: str) -> dict[str, float]:
    return {k: float(v) for k, v in re.findall(r"(\S+)=(\S+)", line)}


def last_in_loop(lines: list[str], step: int) -> tuple[int | None, dict[str, float]]:
    """The last in-loop eval at or before step. The 10B seeds' logs end near step
    16000 (/home filled up at 04:51 and stdout was lost), so theirs is step 14307"""
    found: tuple[int | None, dict[str, float]] = (None, {})
    for line in lines:
        match = re.match(r"step (\d+):", line)
        if match and "eval/suites" in line and int(match.group(1)) <= step:
            found = (
                int(match.group(1)),
                {
                    k.removeprefix("eval/suites/"): v
                    for k, v in metrics(line).items()
                    if k.startswith("eval/suites/")
                },
            )
    return found


def method_metrics(lines: list[str], step: int) -> dict[str, float]:
    """Mean over layers of the expert-norm statistics and the load balance at the
    last train log step (the logit_* metrics are the [N, E] expert norms)"""
    last = None
    for line in lines:
        match = re.match(r"step (\d+):", line)
        if match and "train/loss" in line and int(match.group(1)) <= step:
            last = metrics(line)
    if last is None:
        return {}
    layers = sorted({k.split("/")[2] for k in last if re.match(r"train/moe/L\d+/", k)})

    def mean(key: str) -> float:
        return sum(last[f"train/moe/{layer}/{key}"] for layer in layers) / len(layers)

    return {
        "train_loss": last["train/loss"],
        "tokens_per_second": last["train/tokens_per_second"],
        "max_vio": last["train/moe/max_vio"],
        "experts_per_token": last["train/moe/experts_per_token"],
        "expert_norm_mean": mean("logit_mean"),
        "expert_norm_std_over_tokens_and_experts": mean("logit_std"),
        "expert_norm_vector_norm": last["train/moe/logit_norm"],
        "expert_norm_max": last["train/moe/logit_max"],
        "bias_std_mean_over_layers": mean("bias_std"),
    }


def collapse_metrics(lines: list[str]) -> dict:
    """Max over every logged train step from step 100 on (the first steps are the
    init transient) of each layer's MaxVio and top-1 softmax(norms) score
    (moe/Lxx/top1_score, logged from bb0bdfe on), the layer it occurs in and its
    step. Collapse threshold: MaxVio >= ~3 or top-1 >= ~0.9"""
    best: dict[str, tuple[float, int, int]] = {}
    for line in lines:
        match = re.match(r"step (\d+):", line)
        if not match or "train/loss" not in line or int(match.group(1)) < 100:
            continue
        step = int(match.group(1))
        for layer, key, value in re.findall(
            r"train/moe/L(\d+)/(max_vio|top1_score)=(\S+)", line
        ):
            if key not in best or float(value) > best[key][0]:
                best[key] = (float(value), int(layer), step)
    return {
        f"{key}_max": {"value": v, "layer": layer, "step": step}
        for key, (v, layer, step) in best.items()
    }


def first_above(lines: list[str], layer: int, threshold: float) -> int | None:
    """The first logged train step from step 100 on at which layer's MaxVio exceeds
    threshold, or None if it never does"""
    key = f"train/moe/L{layer:02d}/max_vio"
    for line in lines:
        match = re.match(r"step (\d+):", line)
        if not match or "train/loss" not in line or int(match.group(1)) < 100:
            continue
        value = metrics(line).get(key)
        if value is not None and value > threshold:
            return int(match.group(1))
    return None


def route_check_summary(run: str) -> dict | None:
    """route_check.py over the run's saved checkpoints (fix_check.sbatch): the max over
    checkpoints and layers of the eval-mode MaxVio and mean top-1 score, and layer
    0's at the final checkpoint"""
    path = FIX_CHECK / f"route_check-{run}.json"
    if not path.exists():
        return None
    checks = json.loads(path.read_text())
    worst = {"max_vio": (0.0, "", ""), "score_top1_mean": (0.0, "", "")}
    for check in checks:
        for layer, stats in check["layers"].items():
            for key in worst:
                if stats["eval"][key] > worst[key][0]:
                    worst[key] = (stats["eval"][key], layer, Path(check["checkpoint"]).name)
    final = checks[-1]["layers"]["0"]["eval"]
    return {
        "json": str(path),
        "checkpoints": len(checks),
        "tokens": checks[0]["tokens"],
        **{
            f"{key}_max": {"value": v, "layer": int(layer), "checkpoint": ckpt}
            for key, (v, layer, ckpt) in worst.items()
        },
        "final_layer0": {k: final[k] for k in ("max_vio", "experts_used", "score_top1_mean")},
    }


def heldout(run: str) -> dict | None:
    path = FIX_CHECK / "heldout" / f"{run}.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    return {"json": str(path), "loss": result["loss"], "bpb": result["bpb"]}


def standalone(run: str, step: int) -> tuple[str | None, dict[str, float]]:
    paths = glob.glob(str(CHECKPOINTS / run / f"eval-step{step}-*" / "results.json"))
    if not paths:
        return None, {}
    results = json.loads(Path(paths[0]).read_text())
    return paths[0], {s["suite"]: s["score"] for s in results["suites"]}


def mean_bpb(scores: dict[str, float]) -> float | None:
    if not all(k in scores for k in BPB):
        return None
    return sum(scores[k] for k in BPB) / len(BPB)


def main() -> None:
    runs = []
    for name, kind, rank, seed, job, step, hardware in RUNS:
        lines = log_lines(name, job)
        in_loop_step, in_loop = last_in_loop(lines, step)
        path, scores = standalone(name, step)
        runs.append(
            {
                "run_name": name,
                "flock_url": FLOCK + name,
                "kind": kind,
                "hyperparameter": {"rank": rank},
                "seed": seed,
                "slurm_job": job,
                **hardware,
                "final_step": step,
                "checkpoint_dir": str(CHECKPOINTS / name / f"step-{step}"),
                "train_commit": TRAIN_COMMIT,
                "eval": {
                    "eval_run_name": f"eval-{name}",
                    "eval_run_url": EVAL_RUN_URLS.get(name),
                    "eval_commit": EVAL_COMMIT,
                    "results_json": path,
                    "suites": scores,
                    "mean_bpb": mean_bpb(scores),
                },
                "in_loop_last": {
                    "step": in_loop_step,
                    "suites": in_loop,
                    "mean_bpb": mean_bpb(in_loop),
                },
                "method_metrics": method_metrics(lines, step),
                # added after the fact: these runs predate the top1_score log, so the
                # train-log part has MaxVio only
                "collapse_check": {
                    "train_log": collapse_metrics(lines),
                    "layer0_first_max_vio_above_3": first_above(lines, 0, 3.0),
                    "route_check": route_check_summary(name),
                },
            }
        )

    fixed_runs = []
    for name, kind, options, seed, job, step, hardware, commit in FIXED_RUNS:
        lines = log_lines(name, job)
        in_loop_step, in_loop = last_in_loop(lines, step)
        path, scores = standalone(name, step)
        fixed_runs.append(
            {
                "run_name": name,
                "flock_url": FLOCK + name,
                "kind": kind,
                "router_options": {"rank": 128, "score": "softmax", **options},
                "seed": seed,
                "slurm_job": job,
                **hardware,
                "final_step": step,
                "checkpoint_dir": str(CHECKPOINTS / name / f"step-{step}"),
                "train_commit": commit,
                "eval": {
                    "eval_run_name": f"eval-{name}",
                    "eval_run_url": EVAL_RUN_URLS.get(name),
                    "eval_commit": commit,
                    "results_json": path,
                    "suites": scores,
                    "mean_bpb": mean_bpb(scores),
                },
                "in_loop_last": {
                    "step": in_loop_step,
                    "suites": in_loop,
                    "mean_bpb": mean_bpb(in_loop),
                },
                "heldout": heldout(name),
                "collapse_check": {
                    "train_log": collapse_metrics(lines),
                    "route_check": route_check_summary(name),
                },
                "method_metrics": method_metrics(lines, step),
            }
        )
    fixed_seeds = [r for r in fixed_runs if r["kind"] == "seed" and r["eval"]["suites"]]

    seeds = [r for r in runs if r["kind"] == "seed" and r["eval"]["suites"]]
    seed_mean = (
        {
            k: sum(r["eval"]["suites"][k] for r in seeds) / len(seeds)
            for k in ACC + BPB
        }
        if len(seeds) == 2
        else None
    )
    out = {
        "code": "r2",
        "branch": "exp/moe-r2-autonomy-of-experts",
        "commit": TRAIN_COMMIT,
        "eval_commit": EVAL_COMMIT,
        "eval_commit_note": f"{EVAL_COMMIT} = {TRAIN_COMMIT} + cherry-pick of 8d2209c "
        "(tokenizer loads from the local HF cache first); src/ model code identical",
        "router": "autonomy_of_experts",
        "router_options": {"rank": 128, "score": "softmax", "bias_rate": 1e-3},
        "sweep_winner": {"rank": 256},
        "chosen_value": {"rank": 128},
        "chosen_by": "the sweep winner by the mean of base_easy:qa_bpb, basic_skills:bpb, "
        "mmlu:bpb at the final step (standalone eval) is rank 256 (1.4464), ahead of "
        "rank 128 (1.4550) and rank 64 (1.4612). The seeds ran with rank 128: they "
        "started before the sweep finished, and 128 is within 0.01 of the winner and "
        "not the worst value, so by the coordinator's rule they were kept",
        "hardware_note": "rank64/rank128 tuning on 4x GB200 (micro batch 32); rank256 "
        "tuning (its first GB200 attempt died at startup on HF 429s) and both seeds on "
        "8x H200 (micro batch 16); same 524,288-token global batch, no accumulation",
        "seed_value_note": "the seeds read their rank from seed-rank.args at job start; "
        "both started (03:22, 03:24 CST) before the sweep finished, with the "
        "provisional rank 128",
        "seed_mean": seed_mean,
        "slurm_note": "seed0 (948811): Slurm reports FAILED (exit 1 after the final "
        "checkpoint, during end-of-run logging, when /home filled up at 04:51); "
        "training completed all 19,073 steps. Both seeds' stdout logs stop near step "
        "16000 for the same reason, so method metrics are from their last logged step",
        "rebuild": {
            "how": "from a checkout of the commit: "
            "src.eval_checkpoint.load_checkpoint_model(<checkpoint_dir>, device), or "
            "LlamaCausalLM(ScalingLlamaConfig.from_dict(config.json)) + "
            "src.checkpoint.load_unique_state_dict(model, dir/moe_model.safetensors). "
            "config.json has router='autonomy_of_experts' and router_options.rank; "
            "importing src.model registers the router and builds AutonomyOfExpertsBlock "
            "(src/aoe.py)",
            "weights": "model.layers.<i>.mlp.experts.<e>.{gate_down [r,d], gate_proj "
            "[512,r], up_proj [512,d], down_proj [d,512]}; router has only the "
            "expert_bias buffer [32]",
            "routing": "norms[t,e] = ||x_t gate_down_e^T||_2 (fp32); scores = "
            "softmax(norms); index = topk(scores + expert_bias, 4); weight = "
            "scores[index] renormalized. Routing.logits = norms, Routing.scores = "
            "softmax(norms); capture_routing / override_routing work unchanged",
        },
        "params_and_flops_s_scale": {
            "B1": {"total": 583650048, "active": 187269120, "train_gflops_per_token": 1.3501},
            "rank64": {"total": 463817472, "active": 188547072, "train_gflops_per_token": 1.3578},
            "rank128": {"total": 495274752, "active": 208994304, "train_gflops_per_token": 1.4805},
            "rank256": {"total": 558189312, "active": 249888768, "train_gflops_per_token": 1.7258},
        },
        "runs": runs,
        "fixed": {
            "note": "the layer-0 collapse fix, a separate configuration; the original "
            "runs above are unchanged. Layer 0 of the original 10B seeds (and of the 2.5B "
            "rank-128 run, MaxVio 6.97 at step 3430) collapsed: the loss-free bias added "
            "after softmax(norms) saturates at a spread of 1 once one expert's norm "
            "dominates. Option (a), the bias on the norms (bias_on='logits', AoE's own "
            "topk(norms + bias), weights softmax(norms[index])), removes that saturation "
            "but does NOT fix the collapse: at bias_rate 1e-3 and 1e-2 one expert's norm "
            "still grows until it is in every token's top 4 (L0 MaxVio 7.0), because "
            "the bias moves the selection and never puts a gradient on the norms. The "
            "paper's auxiliary loss (Eq. 6, aux_loss_coef) does, and fixes it in every "
            "variant tried. The seeds use the paper-exact variant: aux_loss_coef 1e-2, "
            "no loss-free bias (bias_rate 0, so bias_on has no effect)",
            "router_options": {"rank": 128, "score": "softmax", "bias_on": "logits",
                               "bias_rate": 0.0, "aux_loss_coef": 1e-2},
            "chosen_by": "coordinator: the three aux-loss variants tie on held-out loss "
            "(3.2303-3.2327 nats, within ~1 SE), all pass the collapse check; aux1e-2 "
            "alone is one balancing mechanism and the AoE paper's own",
            "train_commit": "e569244",
            "eval_note": "flock eval log returns HTTP 500, so eval_run_url is null; the "
            "results.json path is kept",
            "mid_training_note": "route_check on held-out tokens (eval mode, 16,384 "
            "and 262,144 tokens) finds layer-0 MaxVio 2.3-4.3 at the 10B seeds' middle "
            "checkpoints (seed0 steps 4750-10450, max 4.33 at 8550; seed1 6650-9500, max "
            "3.75), with all 30-32 experts used and top-1 score <= 0.23, falling to "
            "0.04 / 0.03 at step 19073; the training log's layer-0 MaxVio over the same "
            "steps stays <= 0.21 (all layers <= 0.99). Train vs eval mode route "
            "identically and GB200 varlen attention gives the same numbers as H200 FA3 "
            "(fix-check/trainmode-seed0-step-8550.json, gb200varlen-seed0.json); the "
            "gap is unexplained. Layer-0 norms then sit at 58.3 +- 0.73 with per-expert "
            "means within 0.8, so the top 4 turn on ~1% differences. The original seed0 "
            "at step 9500 on the same 262k tokens: MaxVio 7.0, 4 experts used",
            "seed_mean": (
                {
                    k: sum(r["eval"]["suites"][k] for r in fixed_seeds) / len(fixed_seeds)
                    for k in ACC + BPB
                }
                if len(fixed_seeds) == 2
                else None
            ),
            "runs": fixed_runs,
        },
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in runs + fixed_runs:
        print(r["run_name"], r["eval"]["mean_bpb"], r.get("heldout"))
    print(json.dumps(seed_mean))


if __name__ == "__main__":
    main()
