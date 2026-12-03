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
# Flock eval-run links, filled in once `flock eval log` succeeds (it returned 500s)
EVAL_RUN_URLS: dict[str, str] = json.loads(
    (ROOT / "eval-run-urls.json").read_text()
) if (ROOT / "eval-run-urls.json").exists() else {}


def log_lines(run: str, job: int) -> list[str]:
    path = Path(f"logs/{run}-{job}.out")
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
            }
        )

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
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in runs:
        print(r["run_name"], r["eval"]["mean_bpb"], r["in_loop_last"])
    print(json.dumps(seed_mean))


if __name__ == "__main__":
    main()
