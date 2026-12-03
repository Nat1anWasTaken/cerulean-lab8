"""
The held-out LM loss (src/heldout.py) of any checkpoint, on every GPU of one node:

    uv run torchrun --standalone --nproc_per_node=4 -m src.eval_heldout \\
        checkpoints/<run>/step-<N> --recipe-cache /work/u9216411/acd115198/recipe-cache

scripts/heldout.sbatch submits it. The checkpoint is a step-N or weights-step-N folder.
The metrics are the ones training logs at its evals (heldout/loss, /bpb and per
source), from the same rows, forward and loss, so a final checkpoint's number here
matches the training run's last eval up to float rounding. They are logged to the
Flock tracker (project lab8) as a run of their own, <run>-heldout-step<N> (the
training run's name, from the checkpoint's parent folder), and written with the
per-source sums to <run folder>/heldout-step<N>-<recipe name>.json.

Which weights: a MoE checkpoint (moe_model.safetensors, on the MoE experiment
branches) loads through src.eval_checkpoint, as trained, multipliers unfolded. A dense
one loads its Hugging Face export (model.safetensors), where the muP/CompleteP
multipliers are folded into the weights (checkpoint.py): the same function, so its
loss can differ from the in-loop number only by bf16 rounding of the folded weights'
products. Weights stay float32 and the forward runs under bf16 autocast with the
attention kernel train.py picks, as in training.
"""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from .attention import VARLEN_ATTENTION
from .heldout import (
    DEFAULT_RECIPE,
    HeldoutEvaluator,
    load_heldout_recipe,
    metrics_from_sums,
)
from .loggers import WANDB_PROJECT, WandbLogger
from .loss import LinearCrossEntropySum
from .model import LlamaCausalLM, ScalingLlamaConfig
from .tokenizer import load_tokenizer

STEP_PATTERN = re.compile(r"(?:weights-)?step-(\d+)")
MOE_WEIGHTS_FILE = "moe_model.safetensors"


def load_model(folder: Path, device: torch.device) -> LlamaCausalLM:
    """The checkpoint's model as our LlamaCausalLM, float32, in eval mode"""
    if (folder / MOE_WEIGHTS_FILE).is_file():
        # Only the MoE experiment branches have it, and only they write this file
        from .eval_checkpoint import load_checkpoint_model  # ty: ignore[unresolved-import]

        return load_checkpoint_model(folder, device)

    # The Hugging Face export's config has no muP keys, so every multiplier is 1:
    # the plain Llama the export computes. Built here and loaded strictly rather than
    # with from_pretrained, which builds the model on the meta device: the RoPE
    # tables (TableRotaryEmbedding's non-persistent buffers, computed in __init__)
    # would hold garbage
    config = ScalingLlamaConfig.from_pretrained(folder)
    model = LlamaCausalLM(config)
    files = sorted(folder.glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"{folder} holds no model*.safetensors")
    state: dict[str, torch.Tensor] = {}
    for path in files:
        state.update(load_file(str(path)))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # lm_head.weight is tied to the embedding, so the export may leave it out
    missing = [name for name in missing if name != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(
            f"{folder} does not match the model: missing {missing}, "
            f"unexpected {unexpected}"
        )
    return model.to(device=device, dtype=torch.float32).eval()


def default_attention(device: torch.device) -> str:
    """train.py's default_attn_implementation: FA3 on Hopper, cuDNN varlen after"""
    if device.type != "cuda":
        return "sdpa"
    major, _ = torch.cuda.get_device_capability(device)
    return "flash_attention_3" if major == 9 else VARLEN_ATTENTION


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        return None


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "checkpoint", type=Path, help="a step-N or weights-step-N folder"
    )
    parser.add_argument("--heldout", default=DEFAULT_RECIPE, metavar="RECIPE")
    parser.add_argument(
        "--recipe-cache",
        type=Path,
        help="read the held-out recipe and its Lance data from this local copy "
        "(src.recipe.cache), as train.py --recipe-cache",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        help="row length (default: the model's max_position_embeddings, the run's "
        "--seq-len)",
    )
    parser.add_argument(
        "--batch-rows", type=int, default=16, help="rows per forward on each GPU"
    )
    parser.add_argument("--ce-chunk-tokens", type=int, default=16384)
    parser.add_argument("--attn-implementation", help="default: as train.py picks it")
    parser.add_argument("--run-name", help="default: <training run>-heldout-step<N>")
    parser.add_argument("--wandb-project", default=WANDB_PROJECT)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--out", type=Path, help="JSON to write (default: see above)")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    folder = arguments.checkpoint.resolve()
    match = STEP_PATTERN.fullmatch(folder.name)
    if match is None:
        raise ValueError(f"{folder} is not a step-N or weights-step-N folder")
    step = int(match.group(1))
    run = folder.parent.name
    recipe_name = arguments.heldout.rstrip("/").rsplit("/", 1)[-1]
    run_name = arguments.run_name or f"{run}-heldout-step{step}"
    out = arguments.out or folder.parent / f"heldout-step{step}-{recipe_name}.json"

    if "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group("nccl")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = (
        torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    )

    start = time.perf_counter()
    model = load_model(folder, device)
    attention = arguments.attn_implementation or default_attention(device)
    model.set_attn_implementation(attention)
    seq_len = arguments.seq_len or model.config.max_position_embeddings
    seconds_model = time.perf_counter() - start

    tokenizer = load_tokenizer(str(folder))
    named, readable = load_heldout_recipe(arguments.heldout, arguments.recipe_cache)
    evaluator = HeldoutEvaluator(
        readable,
        tokenizer,
        seq_len,
        LinearCrossEntropySum(chunk_tokens=arguments.ce_chunk_tokens),
        batch_rows=arguments.batch_rows,
        device=device,
        rank=rank,
        world_size=world_size,
        recipe_uri=arguments.heldout,
    )

    scoring = time.perf_counter()
    sums = evaluator.sums(model)
    seconds_eval = time.perf_counter() - scoring

    if rank == 0:
        metrics = metrics_from_sums(evaluator.sources, sums)
        result = {
            "checkpoint": str(folder),
            "run": run,
            "step": step,
            "run_name": run_name,
            "metrics": metrics,
            "per_source": {
                source: {"nats": nats, "tokens": int(tokens), "bytes": int(nbytes)}
                for source, (nats, tokens, nbytes) in zip(
                    evaluator.sources, sums.tolist(), strict=True
                )
            },
            "heldout": {**evaluator.config, "named_uri": named.uri},
            "attention": attention,
            "world_size": world_size,
            "batch_rows": arguments.batch_rows,
            "device": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else str(device),
            "git_commit": git_commit(),
            "seconds_model": seconds_model,
            "seconds_eval": seconds_eval,
        }
        print(json.dumps(metrics, indent=1), flush=True)
        print(
            f"eval: {seconds_eval:.1f} s on {world_size} GPU(s); "
            f"data loaded in {evaluator.config['seconds']:.1f} s",
            flush=True,
        )
        partial = out.with_name(out.name + ".partial")
        partial.write_text(json.dumps(result, indent=1))
        partial.rename(out)
        print(f"wrote {out}", flush=True)

        if not arguments.no_wandb:
            config = {
                k: v for k, v in result.items() if k not in ("metrics", "per_source")
            }
            logger = WandbLogger(arguments.wandb_project, run_name, config)
            logger.log(
                {**metrics, "eval_time/heldout_seconds": seconds_eval}, step=step
            )
            logger.finish()

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
