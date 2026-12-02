import argparse
import dataclasses
import json
import logging
import math
import os
import shlex
from collections import namedtuple
from pathlib import Path
from typing import Any

import torch

from src.attention import VARLEN_ATTENTION
from src.checkpoint import PretrainedCheckpointer
from src.documents import limit_lance_threads
from src.evaluation import FlockEvaluator, parse_eval_spec
from src.flops import active_parameters, peak_flops, training_flops_per_token
from src.hooks import parse_stop_condition
from src.loggers import WANDB_PROJECT, ConsoleLogger, WandbLogger
from src.loss import LinearCrossEntropySum
from src.model import LlamaCausalLM, ScalingLlamaConfig
from src.moe import ROUTERS
from src.optimizer import DECAY_SHAPES, build_muon_adamw, build_warmup_stable_decay
from src.recipe.cache import localize_recipe
from src.recipe.recipe import load_recipe
from src.recipe_loader import RecipeDataLoader
from src.tokenizer import load_tokenizer
from src.trainer import Trainer, TrainingConfig

TOKENIZER_NAME = "meta-llama/Llama-3.2-1B"
VOCAB_SIZE = 128256


DistributedData = namedtuple("DistributedData", ["rank", "world_size", "device"])


def setup_distributed(requested: str | None) -> DistributedData:
    if "WORLD_SIZE" not in os.environ:
        return DistributedData(rank=0, world_size=1, device=pick_device(requested))

    local_rank = int(os.environ["LOCAL_RANK"])

    if torch.cuda.is_available() and requested != "cpu":
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group("nccl")
        device = torch.device("cuda", local_rank)
    else:
        torch.distributed.init_process_group("gloo")
        device = torch.device("cpu")

    return DistributedData(
        rank=torch.distributed.get_rank(),
        world_size=torch.distributed.get_world_size(),
        device=device,
    )


@dataclasses.dataclass(frozen=True)
class ModelSize:
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_query_heads: int
    num_key_value_heads: int
    # A MoE preset's experts; num_experts = 0 is a dense size. The --num-experts,
    # --experts-per-token, --shared-experts and --expert-intermediate-size flags
    # override them one by one
    num_experts: int = 0
    experts_per_token: int = 0
    shared_experts: int = 0
    expert_intermediate_size: int = 0


# The reference configurations from LAB.md, plus a tiny one for local smoke tests, and
# the MoE scales Lab 8's experiments share. "S" is Stage 1's scale, used by every Stage 1
# experiment (B1 and every "B1 + one change"), so they differ only in their router:
# 32 routed experts + 1 shared, top-4, fine-grained (each expert 1/6 of the 150M's MLP)
MODEL_SIZES = {
    "debug": ModelSize(2, 128, 512, 4, 2),
    "150M": ModelSize(6, 768, 3072, 12, 3),
    "300M": ModelSize(9, 1024, 5184, 16, 4),
    "500M": ModelSize(11, 1536, 4672, 24, 6),
    "750M": ModelSize(13, 1792, 5888, 28, 7),
    "1B": ModelSize(15, 1792, 8000, 28, 7),
    "S": ModelSize(12, 768, 3072, 12, 3, 32, 4, 1, 512),
}


class ArgsFileParser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, arg_line: str) -> list[str]:
        """
        One line of an @FILE: shell-like words (`--model-size S`, quotes for JSON),
        with blank lines and `#` comments skipped
        """
        return shlex.split(arg_line, comments=True)


def parse_arguments() -> argparse.Namespace:
    # @FILE reads arguments from FILE where it stands on the command line: shared run
    # setups live in configs/ (e.g. @configs/stage1-s.args, Lab 8's Stage 1 scale). A
    # flag given after it overrides the file's, except a repeatable one (--eval,
    # --stop-when), which adds to it
    parser = ArgsFileParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        fromfile_prefix_chars="@",
    )

    parser.add_argument(
        "--recipe",
        required=True,
        help="compiled version 3 recipe directory from src/recipe/ (convert older "
        "ones with python -m src.recipe.convert)",
    )
    parser.add_argument(
        "--recipe-cache",
        type=Path,
        help="read the recipe and its Lance data from this local copy, made by "
        "python -m src.recipe.cache, instead of S3. Same data in the same order; "
        "the run still logs the S3 --recipe URI",
    )
    parser.add_argument(
        "--loader-workers",
        type=int,
        default=4,
        help="DataLoader worker processes per rank, each taking and tokenizing "
        "chunks of documents (0: on the main process, for debugging)",
    )
    parser.add_argument("--model-size", choices=MODEL_SIZES, required=True)
    parser.add_argument("--total-tokens", type=int, required=True)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    # Replaces --grad-accum-steps: the global batch is part of the recipe, while the
    # micro batch and GPU count only decide how it is computed
    parser.add_argument(
        "--global-batch-tokens",
        type=int,
        default=4096 * 8 * 16,
        help="tokens per optimizer step summed over all ranks (default: 524,288, "
        "the best of 131k-4M in the hp-sweep-dolma sweep at 150M / 5B tokens)",
    )

    # muP: hyperparameters are tuned on --mup-base-size and transferred. Muon's lr is in
    # spectral units (update spectral norm per step), not comparable to the AdamW lr
    parser.add_argument(
        "--mup-base-size",
        choices=MODEL_SIZES,
        help="model size whose hyperparameters this run transfers from (default: none, "
        "i.e. plain SP with every multiplier at 1)",
    )
    parser.add_argument("--embedding-multiplier", type=float, default=1.0)

    # Mixture of experts (src/moe.py): every decoder layer's MLP becomes a MoE block
    parser.add_argument(
        "--num-experts",
        type=int,
        help="routed experts per MoE layer (default: the --model-size preset's, 0 for "
        "a dense size, i.e. the dense model)",
    )
    parser.add_argument(
        "--experts-per-token",
        type=int,
        help="routed experts each token is meant to use: k for top-k routers "
        "(default: the preset's)",
    )
    parser.add_argument(
        "--shared-experts",
        type=int,
        help="shared experts every token goes through, each of "
        "--expert-intermediate-size (default: the preset's)",
    )
    parser.add_argument(
        "--expert-intermediate-size",
        type=int,
        help="SwiGLU intermediate size of one expert (default: the preset's)",
    )
    parser.add_argument(
        "--mup-base-expert-intermediate-size",
        type=int,
        help="the --mup-base-size model's --expert-intermediate-size (default: this "
        "run's, i.e. no muP width scaling for experts)",
    )
    parser.add_argument(
        "--router",
        choices=sorted(ROUTERS),
        default="softmax_topk",
        help="registered router class (src/moe.py, register_router)",
    )
    parser.add_argument(
        "--router-options",
        type=json.loads,
        default={},
        help="keyword arguments for the router, as a JSON object, e.g. '{\"bias_rate\": 1e-3}'",
    )
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--adamw-lr", type=float, default=3e-3)
    parser.add_argument(
        "--muon-weight-decay",
        type=float,
        default=0.015,
        help="per-step hidden decay is muon_lr * this, scaled by 1 / m_in per matrix",
    )
    parser.add_argument("--adamw-weight-decay", type=float, default=0.1)
    parser.add_argument("--adamw-beta1", type=float, default=0.9)
    parser.add_argument("--adamw-beta2", type=float, default=0.99)
    parser.add_argument("--adamw-eps", type=float, default=1e-12)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--decay-fraction", type=float, default=0.4)
    parser.add_argument(
        "--decay-shape",
        choices=DECAY_SHAPES,
        default="power",
        help="how the lr falls over the decay: linear, power (remaining ** "
        "--decay-power) or 1-sqrt (1 - sqrt(progress))",
    )
    parser.add_argument(
        "--decay-power",
        type=float,
        default=1.25,
        help="exponent of --decay-shape power",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--log-every-steps", type=int, default=10)
    parser.add_argument(
        "--eval-every-steps", type=int, help="default: every 10%% of training"
    )
    parser.add_argument(
        "--eval",
        action="append",
        default=[],
        metavar="NAME[@SPLIT]",
        help="required, repeatable: a flock suite or task to score at every eval, by its "
        "flock.eval.tasks registry name (as `flock eval run --suite/--task` takes it), "
        "on its own split or on SPLIT, e.g. --eval paloma@val or --eval paloma (test)",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        help="score only each task's first N docs, for debug runs (default: all)",
    )
    parser.add_argument(
        "--stop-when",
        action="append",
        default=[],
        metavar="METRIC<=VALUE",
        help="repeatable: end training early, with a checkpoint, once a logged metric "
        "crosses VALUE (<=, <, >=, >), e.g. "
        "--stop-when 'macro/paloma/bits_per_byte<=1.15'. eval/... and macro/... metrics "
        "are checked after each eval, so --eval-every-steps sets how soon a stop is seen",
    )
    parser.add_argument(
        "--ckpt-every-steps", type=int, help="default: about every 5%% of training"
    )
    parser.add_argument(
        "--snapshot-fractions",
        type=parse_fractions,
        default=(),
        metavar="F1,F2,...",
        help="also save a weights-only snapshot (weights-step-N: model files, no "
        "resume state) after these fractions of training, e.g. 0.0025,0.005,0.01, for "
        "analyses of how routing settles early (default: none). Steps that fall on a "
        "full checkpoint save only that",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the newest checkpoint in the run's checkpoint directory. A run "
        "started in Lab 7 logged to lab7-data-curation: pass --wandb-project "
        "lab7-data-curation too, or its history continues in a new run under lab8",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        help="start this new run from another run's checkpoint (a step-N directory): "
        "model, optimizer, schedule step, data stream and tokens_seen all carry over, "
        "under this run's own name. For WSD decay branches off a stable-phase checkpoint. "
        "Once the run holds checkpoints of its own, --resume continues those instead",
    )

    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument(
        "--run-name",
        required=True,
        help="names the wandb run and the checkpoint directory, so runs never overwrite",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="model init; the data order comes from the recipe's own seed",
    )
    parser.add_argument("--tokenizer", default=TOKENIZER_NAME)
    parser.add_argument("--device", help="default: cuda, else mps, else cpu")
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="torch.compile the model, on by default (--no-compile turns it off)",
    )
    parser.add_argument(
        "--shard-optimizer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="with several CUDA GPUs, split the optimizer state and work across them "
        "(src/sharded_optimizer.py) instead of DDP: the same update, from a "
        "reduce-scatter of the gradients and an all-gather of the weights. On by "
        "default; --no-shard-optimizer runs DDP. One GPU and CPU/MPS runs never shard",
    )
    parser.add_argument(
        "--ce-chunk-tokens",
        type=int,
        # Fastest on an H200 at 150M (2048-16384 tried): ~8 GB of bf16 [C, V] transients
        default=16384,
        help="positions per chunk of the fused lm_head + cross entropy; the largest "
        "transient is chunk x vocab logits (bf16) plus their gradient",
    )
    parser.add_argument(
        "--attn-implementation",
        help=f"default: flash_attention_3 on Hopper, {VARLEN_ATTENTION} on newer CUDA "
        "GPUs (Blackwell), else sdpa",
    )
    parser.add_argument("--no-wandb", action="store_true", help="log to console only")
    parser.add_argument(
        "--wandb-project",
        default=WANDB_PROJECT,
        help=f"Flock tracker project to log to (default: {WANDB_PROJECT}, the one the "
        "OJ reads)",
    )

    arguments = parser.parse_args()

    # No default: which eval a run is judged by is a choice each run makes
    if not arguments.eval:
        parser.error(
            "--eval is required: name the flock suite or task to score during training, "
            "e.g. --eval paloma@val (Paloma's val split) or --eval paloma (its test "
            "split, what `flock eval run --suite paloma` scores)"
        )
    for text in arguments.eval:
        try:
            parse_eval_spec(text)
        except ValueError as error:
            parser.error(str(error))
    if arguments.eval_limit is not None and arguments.eval_limit < 1:
        parser.error("--eval-limit must be at least 1")
    for text in arguments.stop_when:
        try:
            parse_stop_condition(text)
        except ValueError as error:
            parser.error(str(error))

    return arguments


def parse_fractions(text: str) -> tuple[float, ...]:
    """'0.0025,0.005' -> (0.0025, 0.005), each in (0, 1)"""
    try:
        fractions = tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"not comma-separated numbers: {text!r}")
    if not all(0 < fraction < 1 for fraction in fractions):
        raise argparse.ArgumentTypeError(f"fractions must be in (0, 1): {text!r}")
    return fractions


def snapshot_steps(fractions: tuple[float, ...], total_steps: int) -> tuple[int, ...]:
    """The step after which each fraction of training ends, rounded, at least 1, sorted
    without repeats (short runs map nearby fractions onto one step)"""
    return tuple(
        sorted({max(1, round(fraction * total_steps)) for fraction in fractions})
    )


def default_ckpt_every_steps(total_steps: int, log_every_steps: int) -> int:
    """
    About every 5% of training, rounded down to a multiple of the log interval
    """
    every = total_steps // 20 // log_every_steps * log_every_steps
    return max(every, log_every_steps)


def pick_device(requested: str | None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_attn_implementation(device: torch.device) -> str:
    """
    FA3 on Hopper (H200). It runs on nothing newer, so Blackwell (GB200) takes PyTorch's
    cuDNN varlen attention, which packs documents the same way. CPU and MPS debug runs
    fall back to SDPA
    """
    if device.type != "cuda":
        return "sdpa"
    major, _ = torch.cuda.get_device_capability(device)
    return "flash_attention_3" if major == 9 else VARLEN_ATTENTION


def scheduler_decay_start(total_steps: int, decay_fraction: float) -> int:
    """The first step of the WSD decay, as build_warmup_stable_decay computes it"""
    return total_steps - max(1, math.ceil(total_steps * decay_fraction))


def check_branch_point(
    checkpoint: Path, total_steps: int, tokens_per_step: int, decay_start: int
) -> None:
    """
    Refuse an --init-from checkpoint this run's schedule can't continue smoothly.

    The LR multiplier depends only on the step, so a checkpoint taken while the source
    run's LR was constant (after warmup, before its decay) continues exactly as if this
    run had been that long from the start, provided this run's decay starts at or after
    the checkpoint's step: the multiplier is 1.0 up to decay_start either way
    """
    state_path = checkpoint / "trainer_state.json"
    if not (checkpoint / "resume.pt").is_file() or not state_path.is_file():
        raise FileNotFoundError(f"--init-from {checkpoint} is not a step-N checkpoint")

    state = json.loads(state_path.read_text())
    step, tokens_seen = state["step"], state["tokens_seen"]
    if tokens_seen != step * tokens_per_step:
        raise ValueError(
            f"--init-from {checkpoint}: {tokens_seen:,} tokens in {step} steps is not "
            f"{tokens_per_step:,} per step; use the source run's --global-batch-tokens"
        )
    if step >= total_steps:
        raise ValueError(
            f"--init-from {checkpoint} is at step {step}, not before this run's last "
            f"step {total_steps}"
        )
    if step > decay_start:
        raise ValueError(
            f"--init-from {checkpoint} is at step {step}, after this run's decay starts "
            f"(step {decay_start}): the LR would jump down at the branch. Lower "
            "--decay-fraction or raise --total-tokens"
        )


def build_model_config(
    size: ModelSize,
    base_size: ModelSize | None,
    embedding_multiplier: float,
    seq_len: int,
    bos_token_id: int,
    eos_token_id: int,
    moe: dict[str, Any] | None = None,
) -> ScalingLlamaConfig:
    """
    moe: ScalingLlamaConfig's mixture-of-experts fields (num_experts, ...), or None
    for the dense model
    """
    base_size = base_size or size
    return ScalingLlamaConfig(
        **(moe or {}),
        base_hidden_size=base_size.hidden_size,
        base_intermediate_size=base_size.intermediate_size,
        base_num_hidden_layers=base_size.num_layers,
        embedding_multiplier=embedding_multiplier,
        vocab_size=VOCAB_SIZE,
        hidden_size=size.hidden_size,
        intermediate_size=size.intermediate_size,
        num_hidden_layers=size.num_layers,
        num_attention_heads=size.num_query_heads,
        num_key_value_heads=size.num_key_value_heads,
        max_position_embeddings=seq_len,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        rms_norm_eps=1e-5,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    )


def moe_config(arguments: argparse.Namespace) -> dict[str, Any] | None:
    """
    The MoE fields of the model config: the --model-size preset's experts, each
    overridden by its flag when given. None for a dense run
    """
    size = MODEL_SIZES[arguments.model_size]

    def pick(flag: int | None, preset: int) -> int:
        return preset if flag is None else flag

    num_experts = pick(arguments.num_experts, size.num_experts)
    if num_experts == 0:
        return None
    return {
        "num_experts": num_experts,
        "num_experts_per_tok": pick(
            arguments.experts_per_token, size.experts_per_token
        ),
        "num_shared_experts": pick(arguments.shared_experts, size.shared_experts),
        "moe_intermediate_size": pick(
            arguments.expert_intermediate_size, size.expert_intermediate_size
        ),
        "base_moe_intermediate_size": arguments.mup_base_expert_intermediate_size,
        "router": arguments.router,
        "router_options": arguments.router_options,
    }


def prepare_training_model(
    model: LlamaCausalLM,
    world_size: int,
    device: torch.device,
    compile: bool,
    sharded_optimizer: bool = False,
) -> LlamaCausalLM | torch.nn.parallel.DistributedDataParallel:
    """
    The module training runs: the model wrapped in DDP when there are several ranks
    (unless a sharded optimizer reduces the gradients instead), then compiled unless
    compile is off. src/bench_train.py prepares its model the same way, so the two
    measure the same thing
    """
    training_model: LlamaCausalLM | torch.nn.parallel.DistributedDataParallel = model

    if world_size > 1 and not sharded_optimizer:
        # DDP takes devices only for a CUDA module; a CPU one (gloo debug runs) takes none
        on_cuda = device.type == "cuda"
        training_model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if on_cuda else None,
            output_device=device if on_cuda else None,
            # The gradients are views into DDP's all-reduce buckets, not separate
            # tensors copied into them after every backward
            gradient_as_bucket_view=True,
            # Under torch.compile, DDP splits the graph at every bucket boundary, each a
            # fusion barrier. The default 25 MB made ~30 graphs at 1B; 200 MB gave 5%
            # more throughput on 4 GB200s (4 micro batches per step)
            bucket_cap_mb=200,
            # The only buffers are RoPE's tables, built the same on every rank and never
            # changed, so DDP need not broadcast them before every forward
            broadcast_buffers=False,
        )

    # Compile after wrapping, so dynamo sees DDP and keeps all-reduce overlapped with backward
    if compile:
        # transformers' flash-attention path logs a warning_once (fp32 q/k cast back to bf16)
        # inside the compiled region, which dynamo can't trace: a graph break in every layer
        torch._dynamo.config.ignore_logging_functions.add(logging.Logger.warning_once)
        # The hub FA3 op has no fake impl, so attention still splits into frames that guard
        # on module.layer_idx: one compiled entry per layer, two under DDP (train + eval)
        torch._dynamo.config.recompile_limit = max(
            8, 2 * model.config.num_hidden_layers + 4
        )
        training_model.compile()
        # The unwrapped model, which the DDP compile above doesn't cover, was compiled for
        # eval. Eval no longer goes through it (TrainingScorer calls model.forward,
        # uncompiled), but DDP's forward calls the module, so it is left as it was rather
        # than risk changing how training traces
        if training_model is not model:
            model.compile()

    return training_model


def main() -> None:
    # Before anything opens a Lance dataset (the cache check does): every rank would
    # otherwise start two pools of a thread per CPU for it
    limit_lance_threads(4)
    arguments = parse_arguments()
    torch.manual_seed(arguments.seed)

    rank, world_size, device = setup_distributed(arguments.device)

    tokens_per_micro_step = arguments.seq_len * arguments.micro_batch_size * world_size
    if arguments.global_batch_tokens % tokens_per_micro_step != 0:
        raise ValueError(
            f"global_batch_tokens ({arguments.global_batch_tokens}) must be divisible by "
            f"seq_len * micro_batch_size * world_size ({tokens_per_micro_step})"
        )

    grad_accum_steps = arguments.global_batch_tokens // tokens_per_micro_step
    tokens_per_step = arguments.global_batch_tokens

    if arguments.total_tokens % tokens_per_step != 0:
        raise ValueError(
            f"total_tokens ({arguments.total_tokens}) must be divisible by "
            f"tokens_per_step ({tokens_per_step})"
        )

    total_steps = math.ceil(arguments.total_tokens / tokens_per_step)

    training_config = TrainingConfig(
        total_tokens=arguments.total_tokens,
        seq_len=arguments.seq_len,
        micro_batch_size=arguments.micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        max_grad_norm=arguments.max_grad_norm,
        log_every_steps=arguments.log_every_steps,
        eval_every_steps=arguments.eval_every_steps or max(1, total_steps // 10),
        ckpt_every_steps=arguments.ckpt_every_steps
        or default_ckpt_every_steps(total_steps, arguments.log_every_steps),
        snapshot_steps=snapshot_steps(arguments.snapshot_fractions, total_steps),
    )

    tokenizer = load_tokenizer(arguments.tokenizer)
    bos_token_id = tokenizer.bos_token_id
    eos_token_id = tokenizer.eos_token_id
    if bos_token_id is None or eos_token_id is None:
        raise ValueError("tokenizer must have bos_token_id and eos_token_id")

    model_config = build_model_config(
        MODEL_SIZES[arguments.model_size],
        MODEL_SIZES[arguments.mup_base_size] if arguments.mup_base_size else None,
        arguments.embedding_multiplier,
        arguments.seq_len,
        bos_token_id,
        eos_token_id,
        moe=moe_config(arguments),
    )
    model = LlamaCausalLM(model_config).to(device)

    attn_implementation = arguments.attn_implementation or default_attn_implementation(
        device
    )
    model.set_attn_implementation(attn_implementation)

    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    num_active_parameters = active_parameters(model_config)
    if rank == 0:
        print(
            f"model: {arguments.model_size}, {num_parameters:,} parameters "
            f"({num_active_parameters:,} active) on {device}, "
            f"attention: {attn_implementation}"
        )
        if num_active_parameters > 1_000_000_000:
            print(
                f"warning: {num_active_parameters:,} active parameters, above Lab 8's "
                "1B limit"
            )

    # NCCL's collectives are what the sharded optimizer runs on, so only CUDA ranks
    # shard; one GPU has nothing to shard
    shard_optimizer = (
        arguments.shard_optimizer and world_size > 1 and device.type == "cuda"
    )
    optimizer = build_muon_adamw(
        model,
        muon_lr=arguments.muon_lr,
        adamw_lr=arguments.adamw_lr,
        muon_weight_decay=arguments.muon_weight_decay,
        adamw_weight_decay=arguments.adamw_weight_decay,
        adamw_betas=(arguments.adamw_beta1, arguments.adamw_beta2),
        adamw_eps=arguments.adamw_eps,
        compile=arguments.compile,
        shard=shard_optimizer,
    )
    scheduler = build_warmup_stable_decay(
        optimizer,
        total_steps=total_steps,
        warmup_steps=arguments.warmup_steps,
        decay_fraction=arguments.decay_fraction,
        decay_shape=arguments.decay_shape,
        decay_power=arguments.decay_power,
    )

    training_model = prepare_training_model(
        model,
        world_size,
        device,
        compile=arguments.compile,
        sharded_optimizer=shard_optimizer,
    )

    loss_fn = LinearCrossEntropySum(
        chunk_tokens=arguments.ce_chunk_tokens, compile=arguments.compile
    )
    recipe = load_recipe(arguments.recipe)

    # Compilers add a small margin on top, since the ranks' shares vary a little and
    # the packer drops each rank's last partial row
    if recipe.total_tokens < arguments.total_tokens:
        raise ValueError(
            f"recipe {recipe.uri} holds {recipe.total_tokens:,} tokens, fewer than "
            f"--total-tokens {arguments.total_tokens:,}"
        )
    if recipe.tokenizer != arguments.tokenizer:
        raise ValueError(
            f"recipe {recipe.uri} was tokenized with {recipe.tokenizer}, "
            f"not {arguments.tokenizer}"
        )

    # Where the recipe came from, for the run's config, even when read from the cache
    recipe_uri = recipe.uri
    if arguments.recipe_cache is not None:
        recipe = localize_recipe(recipe, arguments.recipe_cache)
        if rank == 0:
            print(f"recipe: reading {recipe_uri} from {recipe.uri}")

    # Each rank takes, tokenizes and packs only its own 1/world_size of the documents
    train_data = RecipeDataLoader(
        recipe,
        arguments.seq_len,
        arguments.micro_batch_size,
        rank=rank,
        world_size=world_size,
        workers=arguments.loader_workers,
        pin_memory=device.type == "cuda",
    )

    # Every rank scores its share of the eval tasks, so every rank needs an evaluator:
    # a rank without one would skip the eval gather and hang the others
    evaluator = FlockEvaluator(
        [parse_eval_spec(text) for text in arguments.eval],
        model,
        tokenizer,
        max_length=arguments.seq_len,
        limit=arguments.eval_limit,
        rank=rank,
        world_size=world_size,
    )

    run_config: dict[str, object] = {
        **vars(arguments),
        "recipe_uri": recipe_uri,
        "recipe_total_tokens": recipe.total_tokens,
        "recipe_tokens_estimated": recipe.tokens_estimated,
        "recipe_repeated_tokens": recipe.repeated_tokens,
        "recipe_phases": [
            {"name": phase.name, "tokens": phase.tokens} for phase in recipe.phases
        ],
        "output_dir": str(arguments.output_dir),
        "model": model_config.to_dict(),
        "num_parameters": num_parameters,
        "active_parameters": num_active_parameters,
        "tokens_per_step": tokens_per_step,
        "world_size": world_size,
        "grad_accum_steps": grad_accum_steps,
        "total_steps": total_steps,
        "training": dataclasses.asdict(training_config),
        "initialization": (
            f"muP: hidden normal(0, {model_config.initializer_range} * sqrt(base_fan_in "
            "/ fan_in)), embedding constant std; logits * base_d / d, residual branches "
            "* base_L / L (CompleteP alpha=1), embedding * embedding_multiplier"
        ),
        "optimizer": (
            "Muon(spectral_unclamped) for decoder 2D weights with wd / m_in, "
            "AdamW for the tied embedding and RMSNorm gains"
        ),
        "schedule": "linear warmup, constant, linear decay to 0 (WSD)",
        "attention": attn_implementation,
    }

    run_dir = arguments.output_dir / arguments.run_name
    checkpointer = PretrainedCheckpointer(run_dir, tokenizer)
    resume_from = checkpointer.latest()

    # Checked before wandb starts, so a refused launch leaves no empty run behind
    if arguments.resume and resume_from is None:
        raise FileNotFoundError(f"--resume, but {run_dir} holds no checkpoint")
    if not arguments.resume and resume_from is not None:
        raise FileExistsError(
            f"{run_dir} already holds {resume_from.name}; pass --resume to continue "
            "it, or pick a new --run-name"
        )
    # A branch run starts from the other run's checkpoint only until it has its own
    if resume_from is None and arguments.init_from is not None:
        resume_from = arguments.init_from
        check_branch_point(
            resume_from,
            total_steps,
            tokens_per_step,
            scheduler_decay_start(total_steps, arguments.decay_fraction),
        )
        run_config["init_from"] = str(resume_from)

    if arguments.no_wandb or rank != 0:
        logger: ConsoleLogger | WandbLogger = ConsoleLogger()
    else:
        logger = WandbLogger(arguments.wandb_project, arguments.run_name, run_config)

    trainer = Trainer(
        model=training_model,
        train_data=train_data,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        evaluator=evaluator,
        ckpt=checkpointer,
        logger=logger,
        cfg=training_config,
        data_stats=train_data.stats,
        hooks=[parse_stop_condition(text) for text in arguments.stop_when],
        flops_per_token=training_flops_per_token(model_config, arguments.seq_len),
        peak_flops=peak_flops(device),
    )

    if resume_from is not None:
        trainer.load_checkpoint(resume_from)
        if rank == 0:
            print(f"resumed from {resume_from}")

    if rank == 0:
        print(f"training {total_steps} steps of {tokens_per_step:,} tokens")
    trainer.train()

    if isinstance(logger, WandbLogger):
        logger.run.summary["total_tokens"] = trainer.state.tokens_seen
        if trainer.stop_reason is not None:
            logger.run.summary["stop_reason"] = trainer.stop_reason
        logger.finish()

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
