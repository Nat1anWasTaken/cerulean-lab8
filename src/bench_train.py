"""
Training throughput and MFU on synthetic packed data: the model, loss, optimizer, DDP
and torch.compile setup of train.py, driven by the same Trainer, with no recipe, S3,
eval or checkpoints. For measuring a performance change without the data pipeline.

    torchrun --standalone --nproc_per_node=4 -m src.bench_train --model-size 1B \\
        --micro-batch-size 16 --steps 30 --run-name debug-bench-train-1b-4gpu

On a compute node, see scripts/bench-train.sbatch. It logs train/mfu and
train/tokens_per_second every --log-every-steps steps, like a training run; the first
log interval includes compilation. Real data costs a little more than this: the loader
shares the CPUs, and Trainer counts the time it waits for a batch.

Each synthetic row is packed with documents of random lengths, exponentially
distributed around --mean-document-tokens, so attention sees document boundaries as in
training: varlen attention's work, unlike the MFU formula's count, grows with document
length. Tokens are uniform random ids, and the same few batches repeat, so the loss is
meaningless: it falls towards 0 as the model memorizes them.
"""

import argparse
import itertools
import math
from collections.abc import Iterator
from typing import Any

import torch
from transformers import PreTrainedModel

import train
from src.data import Batch
from src.flops import peak_flops, training_flops_per_token
from src.loggers import WANDB_PROJECT, ConsoleLogger, WandbLogger
from src.loss import LinearCrossEntropySum
from src.model import LlamaCausalLM
from src.optimizer import build_muon_adamw, build_warmup_stable_decay
from src.trainer import Trainer, TrainerState, TrainingConfig

# Distinct batches made up front and then cycled: making them as they are needed cost
# the main process enough CPU time to show up as data wait at 150M
SYNTHETIC_BATCHES = 8


class SyntheticPackedData:
    """
    Endless micro batches of random tokens, each row packed with documents whose
    lengths are drawn from an exponential distribution: SYNTHETIC_BATCHES of them,
    repeated. With pin_memory (CUDA), batches are pinned, as RecipeDataLoader's are, so
    the trainer's host-to-device copies are asynchronous
    """

    def __init__(
        self,
        seq_len: int,
        micro_batch_size: int,
        vocab_size: int,
        mean_document_tokens: float,
        seed: int,
        pin_memory: bool,
    ) -> None:
        self.seq_len = seq_len
        self.micro_batch_size = micro_batch_size
        self.vocab_size = vocab_size
        self.mean_document_tokens = mean_document_tokens
        self.generator = torch.Generator().manual_seed(seed)
        self.pin_memory = pin_memory
        self.batches = [self._batch() for _ in range(SYNTHETIC_BATCHES)]

    def __iter__(self) -> Iterator[Batch]:
        # The trainer only reads the batches, so the same pinned tensors can go again
        return itertools.cycle(self.batches)

    def _batch(self) -> Batch:
        shape = (self.micro_batch_size, self.seq_len)
        input_ids = torch.randint(self.vocab_size, shape, generator=self.generator)
        position_ids = torch.stack(
            [self._row_positions() for _ in range(self.micro_batch_size)]
        )
        labels = input_ids.clone()
        if self.pin_memory:
            input_ids, labels, position_ids = (
                tensor.pin_memory() for tensor in (input_ids, labels, position_ids)
            )
        return {"input_ids": input_ids, "labels": labels, "position_ids": position_ids}

    def _row_positions(self) -> torch.Tensor:
        """
        position_ids of one row: 0, 1, 2, ... restarting at every document start. The
        last document is cut at the row's end, as the packer cuts it
        """
        # Enough documents to fill the row, almost surely; more are drawn if not
        lengths = torch.empty(0)
        while lengths.sum() < self.seq_len:
            # At least 1: a mean below one token would otherwise divide by zero
            draws = 2 * self.seq_len // max(1, int(self.mean_document_tokens)) + 1
            more = torch.empty(draws)
            more.exponential_(1 / self.mean_document_tokens, generator=self.generator)
            lengths = torch.cat([lengths, more.ceil()])

        ends = lengths.cumsum(0).long()
        starts = torch.zeros(self.seq_len, dtype=torch.bool)
        starts[0] = True
        starts[ends[ends < self.seq_len]] = True
        # Each position minus the start of its document
        positions = torch.arange(self.seq_len)
        document_starts = positions[starts]
        return positions - document_starts[starts.cumsum(0) - 1]

    # Trainer saves the data position with the final checkpoint
    def state_dict(self) -> dict[str, Any]:
        return {}


class NoCheckpoints:
    """Trainer always saves at the end of training; a benchmark keeps nothing"""

    def save(
        self,
        trainer_state: TrainerState,
        model: PreTrainedModel,
        resume_state: dict[str, Any],
    ) -> None:
        pass

    def save_weights(self, trainer_state: TrainerState, model: PreTrainedModel) -> None:
        pass


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-size", choices=train.MODEL_SIZES, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument(
        "--global-batch-tokens",
        type=int,
        default=4096 * 8 * 16,
        help="tokens per optimizer step over all ranks, as in train.py",
    )
    parser.add_argument("--mean-document-tokens", type=float, default=1024)
    parser.add_argument("--log-every-steps", type=int, default=5)
    parser.add_argument("--ce-chunk-tokens", type=int, default=16384)
    parser.add_argument("--attn-implementation")
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--shard-optimizer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="as in train.py",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", required=True, help="the wandb run")
    parser.add_argument("--wandb-project", default=WANDB_PROJECT)
    parser.add_argument("--no-wandb", action="store_true", help="log to console only")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not math.isfinite(arguments.mean_document_tokens) or (
        arguments.mean_document_tokens <= 0
    ):
        raise ValueError("--mean-document-tokens must be positive and finite")
    torch.manual_seed(arguments.seed)
    rank, world_size, device = train.setup_distributed(None)

    tokens_per_micro_step = arguments.seq_len * arguments.micro_batch_size * world_size
    if arguments.global_batch_tokens % tokens_per_micro_step != 0:
        raise ValueError(
            f"--global-batch-tokens {arguments.global_batch_tokens} is not a multiple "
            f"of seq_len * micro_batch_size * world_size ({tokens_per_micro_step})"
        )

    # Hyperparameters don't change the speed, so the defaults of train.py do
    model_config = train.build_model_config(
        train.MODEL_SIZES[arguments.model_size],
        base_size=None,
        embedding_multiplier=1.0,
        seq_len=arguments.seq_len,
        bos_token_id=0,
        eos_token_id=1,
    )
    model = LlamaCausalLM(model_config).to(device)
    attn_implementation = (
        arguments.attn_implementation or train.default_attn_implementation(device)
    )
    model.set_attn_implementation(attn_implementation)

    # NCCL's collectives are what the sharded optimizer runs on, so only CUDA ranks
    # shard; one GPU has nothing to shard
    shard_optimizer = (
        arguments.shard_optimizer and world_size > 1 and device.type == "cuda"
    )
    optimizer = build_muon_adamw(
        model,
        muon_lr=0.02,
        adamw_lr=3e-3,
        muon_weight_decay=0.015,
        adamw_weight_decay=0.1,
        adamw_betas=(0.9, 0.99),
        compile=arguments.compile,
        shard=shard_optimizer,
    )
    scheduler = build_warmup_stable_decay(
        optimizer, total_steps=arguments.steps, warmup_steps=1, decay_fraction=0.4
    )
    training_model = train.prepare_training_model(
        model,
        world_size,
        device,
        compile=arguments.compile,
        sharded_optimizer=shard_optimizer,
    )

    config = TrainingConfig(
        total_tokens=arguments.steps * arguments.global_batch_tokens,
        seq_len=arguments.seq_len,
        micro_batch_size=arguments.micro_batch_size,
        grad_accum_steps=arguments.global_batch_tokens // tokens_per_micro_step,
        max_grad_norm=1.0,
        log_every_steps=arguments.log_every_steps,
        # Once, after the last step, where Trainer always evaluates and saves
        eval_every_steps=arguments.steps,
        ckpt_every_steps=arguments.steps,
    )
    if arguments.no_wandb or rank != 0:
        logger: ConsoleLogger | WandbLogger = ConsoleLogger()
    else:
        logger = WandbLogger(
            arguments.wandb_project,
            arguments.run_name,
            {
                **vars(arguments),
                "world_size": world_size,
                "attention": attn_implementation,
            },
        )

    trainer = Trainer(
        model=training_model,
        train_data=SyntheticPackedData(
            arguments.seq_len,
            arguments.micro_batch_size,
            train.VOCAB_SIZE,
            arguments.mean_document_tokens,
            seed=arguments.seed + rank,
            pin_memory=device.type == "cuda",
        ),
        loss_fn=LinearCrossEntropySum(
            chunk_tokens=arguments.ce_chunk_tokens, compile=arguments.compile
        ),
        optimizer=optimizer,
        scheduler=scheduler,
        evaluator=None,
        ckpt=NoCheckpoints(),
        logger=logger,
        cfg=config,
        flops_per_token=training_flops_per_token(model_config, arguments.seq_len),
        peak_flops=peak_flops(device),
    )
    trainer.train()

    if isinstance(logger, WandbLogger):
        logger.finish()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
