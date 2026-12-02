"""
Score a MoE checkpoint with flock.eval, as `flock eval run` scores a Hugging Face one:

    uv run python -m src.eval_checkpoint <folder> --suite base_easy:qa_rc --out <dir>

then log <dir>/results.json with `flock eval log` (scripts/eval.sbatch does both).

flock eval run loads a model with transformers' AutoModelForCausalLM and no remote code,
and no stock architecture runs every router of our experiments. So this loads the
checkpoint into our own LlamaCausalLM and runs flock's evaluate() on it, the same task
selection, scoring, suite scores, hashes and results.json: only the model loading is
ours (ScoringModel.from_pretrained is swapped for load_scoring_model while evaluate
runs). The forward is the one training runs, through TrainingScorer, so any router that
trains can be scored, with no export.

As flock eval run scores, the weights are cast to the dtype (bfloat16 by default; the
buffers, such as a router's balancing bias and the RoPE tables, stay float32) and
attention is SDPA, pinned to its memory-efficient kernel. The model is named
local:<digest> in the results, <digest> flock's folder_digest of <folder>: give a folder
holding only the checkpoint's model files (config.json, moe_model.safetensors and the
tokenizer), as scripts/eval.sbatch stages it, so the digest names the weights scored
"""

import argparse
import shlex
import sys
from pathlib import Path
from unittest import mock

import torch
from flock.eval.model import DEFAULT_BATCH_TOKENS, ScoringModel, folder_digest
from flock.eval.run import EvalConfig, evaluate

from .checkpoint import MOE_WEIGHTS_FILE, load_unique_state_dict
from .evaluation import TrainingScorer
from .model import LlamaCausalLM, ScalingLlamaConfig
from .moe import EXPERT_CHOICE_EVAL_ROUTINGS, set_eval_routing
from .tokenizer import load_tokenizer


def load_checkpoint_model(folder: Path, device: torch.device) -> LlamaCausalLM:
    """The MoE checkpoint in folder as our LlamaCausalLM, float32, in eval mode"""
    config = ScalingLlamaConfig.from_pretrained(folder)
    if not config.is_moe:
        raise ValueError(
            f"{folder} holds a dense model: score its plain Llama export with "
            "flock eval run (scripts/eval.sbatch)"
        )
    model = LlamaCausalLM(config)
    # Strict: every weight and persistent buffer (e.g. a router's bias) must be there
    load_unique_state_dict(model, folder / MOE_WEIGHTS_FILE, device)
    return model.to(device).eval()


def load_scoring_model(
    folder: Path,
    name: str,
    digest: str,
    attention: str,
    device: str | torch.device | None,
    dtype: torch.dtype,
    batch_tokens: int,
    add_bos: bool,
    eval_routing: str | None = None,
) -> ScoringModel:
    """
    What ScoringModel.from_pretrained returns for a Hugging Face model, for ours: the
    model on device, its weights in dtype, wrapped to be scored with our forward
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_checkpoint_model(folder, device)
    # Parameters only: a buffer such as a balancing bias keeps its float32 precision
    for parameter in model.parameters():
        parameter.data = parameter.data.to(dtype)
    model.set_attn_implementation(attention)
    if eval_routing is not None:
        set_eval_routing(model, eval_routing)

    max_length = model.config.max_position_embeddings
    return ScoringModel(
        TrainingScorer(model, max_length),
        load_tokenizer(str(folder)),
        name=name,
        max_length=max_length,
        batch_tokens=batch_tokens,
        digest=digest,
        add_bos=add_bos,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="the checkpoint's model files: config.json, moe_model.safetensors, tokenizer",
    )
    parser.add_argument(
        "--suite", action="append", default=[], help="a key of flock's SUITES"
    )
    parser.add_argument(
        "--task", action="append", default=[], help="a key of flock's TASKS"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new or empty folder for results.json and the predictions",
    )
    # bfloat16 only: TrainingScorer's forward runs under bf16 autocast on CUDA, so
    # float32 weights would still be scored in bf16 while the results said float32
    parser.add_argument("--dtype", choices=("bfloat16",), default="bfloat16")
    parser.add_argument("--batch-tokens", type=int, default=DEFAULT_BATCH_TOKENS)
    parser.add_argument("--limit", type=int, help="score each task's first docs only")
    parser.add_argument(
        "--attention",
        default="sdpa",
        help="attention implementation (default: sdpa, as flock eval run)",
    )
    parser.add_argument(
        "--eval-routing",
        choices=EXPERT_CHOICE_EVAL_ROUTINGS,
        help="for an expert_choice router (C1): route in eval mode with its causal "
        "predictor (its default) or with the training-time expert choice, whose "
        "score minus the predictor's is the causal gap",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    folder: Path = arguments.folder
    if not (folder / MOE_WEIGHTS_FILE).is_file():
        raise FileNotFoundError(f"{folder} has no {MOE_WEIGHTS_FILE}")

    digest = folder_digest(folder)
    name = f"local:{digest}"
    if arguments.eval_routing is not None:
        # Another function of the same weights, so another model name
        name += f"-{arguments.eval_routing.replace('_', '-')}"
    config = EvalConfig(
        model=name,
        tasks=tuple(arguments.task),
        suites=tuple(arguments.suite),
        out=arguments.out,
        limit=arguments.limit,
        batch_tokens=arguments.batch_tokens,
        dtype=arguments.dtype,
        command=shlex.join(sys.argv),
    )

    def from_pretrained(
        model_id: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        batch_tokens: int = DEFAULT_BATCH_TOKENS,
        add_bos: bool = False,
    ) -> ScoringModel:
        assert model_id == name
        return load_scoring_model(
            folder,
            name,
            digest,
            arguments.attention,
            device,
            dtype,
            batch_tokens,
            add_bos,
            arguments.eval_routing,
        )

    # evaluate() loads its model with ScoringModel.from_pretrained, after checking the
    # tasks and --out, so a bad name fails before the model loads, as in flock eval run
    with mock.patch.object(ScoringModel, "from_pretrained", from_pretrained):
        results = evaluate(config)

    for suite in results.suites:
        print(f"suites/{suite.suite}: {suite.score}")
    print(f"results in {arguments.out / 'results.json'}")


if __name__ == "__main__":
    main()
