import contextlib
import dataclasses
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import PreTrainedModel

from .attention import (
    VARLEN_ATTENTION,
    packed_attention_kwargs,
    uses_varlen_attention,
)
from .data import Batch, Stateful
from .hooks import TrainerHook
from .loss import CausalLMLossSum
from .moe import RoutingStats
from .param_stats import ParameterStats
from .sharded_optimizer import ShardedMuonAdamW

# Positions of the first micro batch whose logsumexp is logged. The fused loss returns
# the logsumexp of every position for free; the sample keeps the metric as before
LOGIT_SAMPLE = 1024


@dataclass
class TrainingConfig:
    total_tokens: int
    seq_len: int
    micro_batch_size: int
    grad_accum_steps: int
    max_grad_norm: float | None
    log_every_steps: int
    eval_every_steps: int
    ckpt_every_steps: int
    # Steps after which to save a weights-only snapshot (no resume state), on top of
    # the checkpoints: dense early in training, where routing still moves
    snapshot_steps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        positive_fields = (
            "total_tokens",
            "seq_len",
            "micro_batch_size",
            "grad_accum_steps",
            "log_every_steps",
            "eval_every_steps",
            "ckpt_every_steps",
        )

        for name in positive_fields:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than 0")
        if self.seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        if self.total_tokens % self.seq_len != 0:
            raise ValueError("total_tokens must be divisible by seq_len")


@dataclass
class TrainerState:
    step: int = 0
    tokens_seen: int = 0


@dataclass
class EvaluationResult:
    # eval/... metrics to log. Only rank 0's are complete; the other ranks return {}
    metrics: dict[str, float]
    # What the scores were taken on (hashes, doc limit, dtype, batch tokens), for the run
    # config's `validation` key that Flock's leaderboard reads. None on the other ranks
    validation: dict[str, object] | None = None


class Evaluator(Protocol):
    # The eval data should be put into the evaluator when initialized. Every rank calls
    # it at every eval, since the ranks share the work and meet in a collective
    def __call__(
        self,
        model: PreTrainedModel,
    ) -> EvaluationResult:
        raise NotImplementedError


class Checkpointer(Protocol):
    def save(
        self,
        trainer_state: TrainerState,
        model: PreTrainedModel,
        resume_state: dict[str, Any],
    ) -> None:
        raise NotImplementedError

    def save_weights(self, trainer_state: TrainerState, model: PreTrainedModel) -> None:
        raise NotImplementedError


class Logger(Protocol):
    def log(self, data: dict[str, float], step: int) -> None:
        raise NotImplementedError

    def record_validation(self, validation: dict[str, object], step: int) -> None:
        # Called before the eval's metrics are logged at `step`
        raise NotImplementedError


def autocast(device: torch.device) -> contextlib.AbstractContextManager[object]:
    """
    bf16 autocast on CUDA, plain fp32 elsewhere (CPU/MPS debug runs)
    """
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)

    return contextlib.nullcontext()


def forward_batch(
    model: torch.nn.Module,
    batch: Batch,
    device: torch.device,
    varlen: bool,
    pad_documents: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the model on one packed batch, returning the readout hidden states [B, T, d]
    (final norm, scaled by 1/m_d, before lm_head) and the labels they line up with.
    pad_documents: see packed_attention_kwargs
    """
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    position_ids = batch["position_ids"]
    varlen_kwargs: dict[str, torch.Tensor | int] = {}

    if varlen:
        # HF only infers document boundaries from position_ids when the batch size is 1,
        # and pays a GPU sync in every layer to do it. So flatten [B, T] into [1, B*T]
        # and hand the varlen kernel the boundaries directly, computed here on the CPU.
        # Every row starts at position 0, so row edges count as document edges too
        seq_len = input_ids.shape[1]
        input_ids, labels, position_ids = (
            tensor.reshape(1, -1) for tensor in (input_ids, labels, position_ids)
        )
        varlen_kwargs = packed_attention_kwargs(
            position_ids, seq_len, device, pad_documents
        )

    # non_blocking: a blocking host-to-device copy first waits for every queued kernel
    with autocast(device):
        output = model(
            input_ids=input_ids.to(device, non_blocking=True),
            position_ids=position_ids.to(device, non_blocking=True),
            use_cache=False,
            return_logits=False,
            **varlen_kwargs,
        )

    return output.last_hidden_state, labels.to(device, non_blocking=True)


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """
    In-place sum across ranks, unchanged on a single process
    """
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)

    return tensor


def barrier() -> None:
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


class Trainer:
    def __init__(
        self,
        model: PreTrainedModel | DistributedDataParallel,
        train_data: Iterable[Batch],
        loss_fn: CausalLMLossSum,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        evaluator: Evaluator | None,
        ckpt: Checkpointer,
        logger: Logger,
        cfg: TrainingConfig,
        data_stats: Callable[[], dict[str, int]] | None = None,
        hooks: Sequence[TrainerHook] = (),
        flops_per_token: float | None = None,
        peak_flops: float | None = None,
    ) -> None:
        # Note we do not perform any validation here, since we already do it in the config
        self.model = model
        self.raw_model = (
            cast(PreTrainedModel, model.module)
            if isinstance(model, DistributedDataParallel)
            else model
        )
        self.device = self.raw_model.device
        self.varlen = uses_varlen_attention(self.raw_model.config)
        # cuDNN varlen attention builds a plan per document count, so pad the count
        # to a few fixed ones (packed_attention_kwargs). FA3 (H200) keeps no plans
        self.pad_documents = (
            self.raw_model.config._attn_implementation == VARLEN_ATTENTION
        )
        self.rank = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )
        self.world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        self.train_data = train_data
        self.loss_fn = loss_fn
        # lm_head.weight, tied to the embedding. The fused loss applies it, not the model
        self.output_weight = self.raw_model.get_output_embeddings().weight
        self.optimizer = optimizer
        # The sharded optimizer reduces the gradients itself, in place of DDP
        self.sharded = isinstance(optimizer, ShardedMuonAdamW)
        if self.sharded and isinstance(model, DistributedDataParallel):
            raise ValueError("a sharded optimizer reduces the gradients itself, no DDP")
        self.scheduler = scheduler
        self.evaluator = evaluator
        self.ckpt = ckpt
        self.logger = logger
        self.cfg = cfg
        # Per-rank counters of the data stream, summed over ranks on log steps. Every
        # rank must report the same keys, since they share one all-reduce
        self.data_stats = data_stats
        # The global data counters as of the last log step
        self.data_metrics: dict[str, float] = {}
        self.state = TrainerState()
        # Every rank must get the same hooks: whether a step syncs the stop decision
        # depends on there being any
        self.hooks = list(hooks)
        # Why the last train() ended before total_tokens, None if it ran to the end
        self.stop_reason: str | None = None
        # DDP raises on parameters that get no gradient, so every one of these has a grad
        self.params = [p for p in self.raw_model.parameters() if p.requires_grad]
        if self.sharded and [id(p) for p in self.params] != [
            id(p) for p in cast(ShardedMuonAdamW, optimizer).params
        ]:
            raise ValueError(
                "the sharded optimizer lists the parameters in another order"
            )
        # Gradients match on every rank after the all-reduce, so only rank 0 measures them
        self.param_stats = ParameterStats(self.raw_model) if self.rank == 0 else None
        # MoE load metrics (src/moe.py), None for a dense model. Unlike the gradients,
        # each rank's counts are its own, so every rank keeps one and all-reduces them
        self.routing_stats = RoutingStats.for_model(self.raw_model)
        # Model FLOPs per trained token (src/flops.py) and one GPU's peak, for the
        # throughput metrics. Either may be None, which skips the metrics needing it
        self.flops_per_token = flops_per_token
        self.peak_flops = peak_flops

    def train(self) -> None:
        self.model.train()
        train_iter = iter(self.train_data)
        device = self.device

        # [loss_sum, loss_tokens, input_tokens] summed over all ranks since the last log,
        # then [clipped_steps, steps] counted since the last log.
        # float64: token counts reach 1e10, past where float32 holds integers exactly
        log_stats = torch.zeros(5, dtype=torch.float64, device=device)
        log_start_time = time.monotonic()
        # Seconds this rank spent blocked in next(train_iter) since the last log. The
        # GPU may still be busy with queued kernels meanwhile, so this is an upper bound
        # on the data loader's stall, not the stall itself
        data_wait_seconds = 0.0
        # Stop reasons the hooks gave this step, rank 0 only
        stop_reasons: list[str] = []
        self.stop_reason = None

        while self.state.tokens_seen < self.cfg.total_tokens:
            self.optimizer.zero_grad()

            # Get remaining tokens and batch samples
            # tokens_seen counts all ranks, each rank only covers 1/world_size of it
            remaining_tokens = self.cfg.total_tokens - self.state.tokens_seen
            local_remaining_tokens = remaining_tokens // self.world_size
            # Repeats are part of the recipe, so running out of data is an error, never
            # a cue to start the stream over
            data_wait_start = time.perf_counter()
            batches = self._get_batch_samples(train_iter, local_remaining_tokens)
            data_wait_seconds += time.perf_counter() - data_wait_start

            # Same layout as log_stats, for this step only. Kept on the GPU so the
            # micro-batch loop never waits for the GPU to catch up
            step_stats = torch.zeros(3, dtype=torch.float64, device=device)

            # Batches live on the CPU, so the input token count needs no GPU sync.
            # Every rank trims its batches the same way, so all ranks see the same count
            local_input_tokens = sum(batch["input_ids"].numel() for batch in batches)

            # Decided up front, since the extra log stats are gathered during the step
            next_tokens_seen = (
                self.state.tokens_seen + local_input_tokens * self.world_size
            )
            is_last_step = next_tokens_seen >= self.cfg.total_tokens
            is_log_step = (
                self.state.step + 1
            ) % self.cfg.log_every_steps == 0 or is_last_step
            stats = self.param_stats if is_log_step else None
            logit_stats: torch.Tensor | None = None

            # Compute loss and gradients for each batch
            for index, batch in enumerate(batches):
                is_last_micro_batch = index == len(batches) - 1

                sync_context = (
                    self.model.no_sync()
                    if isinstance(self.model, DistributedDataParallel)
                    and not is_last_micro_batch
                    else contextlib.nullcontext()
                )

                with sync_context:
                    hidden, labels = forward_batch(
                        self.model, batch, device, self.varlen, self.pad_documents
                    )
                    # The tied output weight, used outside the DDP forward. Its gradient
                    # still flows through this same backward, so DDP's hook on it fires
                    # once both the embedding and the lm_head parts are accumulated
                    loss = self.loss_fn(hidden, self.output_weight, labels)
                    loss.loss_sum.backward()
                    loss_sum, num_loss_tokens = loss.loss_sum, loss.num_tokens

                # Logit scale, to watch the 1/m_d readout: max over the micro batch and
                # mean logsumexp over LOGIT_SAMPLE positions, both returned by the loss
                if stats is not None and index == 0:
                    logsumexp = loss.logsumexp[:LOGIT_SAMPLE].mean()
                    logit_stats = torch.stack([logsumexp, loss.logit_max])

                # Free the hidden states now, a for loop keeps them alive until the next
                # forward returns
                del hidden, loss

                step_stats[0] += loss_sum.detach()
                step_stats[1] += num_loss_tokens
                step_stats[2] += batch["input_ids"].numel()

            # One all-reduce for all three numbers, so log_stats is already global
            all_reduce_sum(step_stats)
            global_loss_tokens = step_stats[1]

            # The sharded optimizer's reduce-scatter, where DDP all-reduced during the
            # last backward. Each rank then holds only its own share of the averaged
            # gradients: the ones it clips here and updates in step()
            if self.sharded:
                sharded = cast(ShardedMuonAdamW, self.optimizer)
                sharded.reduce_gradients()
                grads = sharded.local_gradients()
                raw_grad_norms = sharded.gradient_norms()
            else:
                grads = cast(list[torch.Tensor], [p.grad for p in self.params])
                raw_grad_norms = torch.stack(
                    torch._foreach_norm(grads, dtype=torch.float32)
                )

            # Normalize gradients by the loss tokens of all ranks, then clip them.
            # DDP (or the reduce-scatter) already averaged them to
            # sum_r(grad_r) / world_size, so multiply by
            # world_size / global_loss_tokens to get sum_r(grad_r) / global_loss_tokens.
            # Every rank holds the same gradients after the all-reduce, so the norm
            # matches too. This is clip_grad_norm_ with the normalization folded in:
            # the norms of the raw gradients times scale are the normalized ones, so a
            # single multiply by scale * clip_coef does both, one pass over the
            # gradients instead of two. It keeps the per-parameter norms it computes
            # anyway for the log. All of it stays on the GPU: scale is a 0-dim tensor
            scale = (self.world_size / global_loss_tokens).float()
            max_norm = float("inf")
            if self.cfg.max_grad_norm is not None:
                max_norm = self.cfg.max_grad_norm
            grad_norms = raw_grad_norms * scale
            grad_norm = torch.linalg.vector_norm(grad_norms)
            # As clip_grads_with_norm_: max_norm / (norm + 1e-6), never above 1
            clip_coef = (max_norm / (grad_norm + 1e-6)).clamp(max=1.0)
            torch._foreach_mul_(grads, scale * clip_coef)

            # Next step
            weights_before = stats.snapshot() if stats is not None else None
            self.optimizer.step()
            # Non-gradient state, e.g. a MoE router's balancing bias (LlamaCausalLM)
            after_optimizer_step = getattr(self.raw_model, "after_optimizer_step", None)
            if after_optimizer_step is not None:
                after_optimizer_step()
            self.scheduler.step()
            param_norms = None
            if stats is not None and weights_before is not None:
                param_norms = stats.norms(weights_before, grad_norms)
            del weights_before

            log_stats[:3] += step_stats
            log_stats[3] += grad_norm > max_norm
            log_stats[4] += 1
            self.state.step += 1
            self.state.tokens_seen = next_tokens_seen

            # Log metrics at the end of each log_every_steps interval and at the last step
            if is_log_step:
                # Every rank joins this all-reduce, not just the one that logs
                self.data_metrics = self._gather_data_stats()
                # The slowest rank holds every other rank back at the gradient
                # all-reduce, so the max over ranks is what matters
                data_wait = torch.tensor(
                    [data_wait_seconds], dtype=torch.float64, device=device
                )
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(
                        data_wait, op=torch.distributed.ReduceOp.MAX
                    )
                # Every rank too: an all-reduce of the routing counts since the last log
                routing_counts = (
                    self.routing_stats.collect()
                    if self.routing_stats is not None
                    else None
                )

                if self.rank == 0:
                    # One GPU -> CPU copy for every value of this log
                    parts = [log_stats, grad_norm.reshape(1), data_wait]
                    if logit_stats is not None:
                        parts.append(logit_stats)
                    if routing_counts is not None:
                        parts.append(routing_counts)
                    if param_norms is not None:
                        parts.append(param_norms.flatten())
                    values = torch.cat([t.double() for t in parts]).tolist()

                    (
                        log_loss_sum,
                        log_loss_tokens,
                        log_input_tokens,
                        log_clipped_steps,
                        log_steps,
                        grad_norm_value,
                        data_wait_max,
                    ) = values[:7]
                    rest = values[7:]
                    elapsed = time.monotonic() - log_start_time
                    metrics = {
                        "train/loss": log_loss_sum / log_loss_tokens,
                        "train/grad_norm": grad_norm_value,
                        "train/clip_fraction": log_clipped_steps / log_steps,
                        "train/step": self.state.step,
                        "train/tokens_per_second": log_input_tokens / elapsed,
                        "train/data_wait_seconds": data_wait_max,
                        "train/data_wait_fraction": data_wait_max / elapsed,
                        "train/total_tokens_seen": self.state.tokens_seen,
                    }
                    metrics.update(self._throughput_metrics(log_input_tokens / elapsed))
                    if logit_stats is not None:
                        (
                            metrics["train/logits/logsumexp"],
                            metrics["train/logits/max"],
                        ) = rest[:2]
                        rest = rest[2:]
                    if self.routing_stats is not None:
                        size = self.routing_stats.num_values()
                        metrics.update(
                            {
                                f"train/{key}": value
                                for key, value in self.routing_stats.to_metrics(
                                    rest[:size]
                                ).items()
                            }
                        )
                        rest = rest[size:]
                    if self.param_stats is not None and param_norms is not None:
                        metrics.update(self.param_stats.to_metrics(rest))
                    metrics.update(
                        {
                            f"data/{key}": value
                            for key, value in self.data_metrics.items()
                        }
                    )
                    # One learning rate per param group, named when the group has a name
                    for index, group in enumerate(self.optimizer.param_groups):
                        name = group.get("name", str(index))
                        metrics[f"train/learning_rate/{name}"] = group["lr"]

                    self.logger.log(metrics, step=self.state.step)
                    stop_reasons += self._run_hooks("on_log", metrics)

                log_stats.zero_()
                log_start_time = time.monotonic()
                data_wait_seconds = 0.0

            # Every rank evaluates its share of the eval tasks with the unwrapped model,
            # since the DDP wrapper would broadcast buffers on every forward. The
            # evaluator's gather already syncs the ranks, so eval needs no barrier
            is_eval_step = (
                self.state.step % self.cfg.eval_every_steps == 0 or is_last_step
            )
            if is_eval_step:
                eval_start = time.monotonic()
                if self.evaluator is not None:
                    result = self.evaluator(self.raw_model)
                    if self.rank == 0:
                        if result.validation is not None:
                            self.logger.record_validation(
                                result.validation, step=self.state.step
                            )
                        self.logger.log(result.metrics, step=self.state.step)
                        stop_reasons += self._run_hooks("on_eval", result.metrics)
                # Don't count eval time as training throughput, but keep the time of
                # the steps since the last log: restarting the clock here would drop
                # them, overstating tokens/s whenever an eval falls between log steps
                log_start_time += time.monotonic() - eval_start

            # Hooks only run on log and eval steps, so only those need the decision
            should_stop = False
            if self.hooks and (is_log_step or is_eval_step) and not is_last_step:
                should_stop = self._sync_stop(bool(stop_reasons))
            if should_stop:
                # The reasons are text, so only rank 0 has them
                self.stop_reason = (
                    "; ".join(stop_reasons) or "stopped by rank 0's hooks"
                )
            stop_reasons = []

            # Checkpoints are saved on rank 0 only, the other ranks wait at the barrier.
            # An early stop saves one too, so the stopped model is kept and can resume
            if (
                self.state.step % self.cfg.ckpt_every_steps == 0
                or is_last_step
                or should_stop
            ):
                checkpoint_start = time.monotonic()
                self.save_checkpoint()
                log_start_time += time.monotonic() - checkpoint_start
            elif self.state.step in self.cfg.snapshot_steps:
                # A full checkpoint already holds these weights, so only between them
                snapshot_start = time.monotonic()
                if self.rank == 0:
                    self.ckpt.save_weights(self.state, self.raw_model)
                barrier()
                log_start_time += time.monotonic() - snapshot_start

            if should_stop:
                if self.rank == 0:
                    print(
                        f"early stop at step {self.state.step} "
                        f"({self.state.tokens_seen:,} tokens): {self.stop_reason}",
                        flush=True,
                    )
                break

    def save_checkpoint(self) -> None:
        """
        Model, optimizer and scheduler match on every rank, so rank 0 saves one copy.
        Only the data position differs, so it is gathered from every rank
        """
        # Every rank: a sharded optimizer gathers its state from all of them
        optimizer_state = self.optimizer.state_dict()
        data_state = cast(Stateful, self.train_data).state_dict()
        data_states: list[Any] | None = (
            [None] * self.world_size if self.rank == 0 else None
        )

        if torch.distributed.is_initialized():
            torch.distributed.gather_object(data_state, data_states, dst=0)
        else:
            data_states = [data_state]

        if self.rank == 0:
            self.ckpt.save(
                self.state,
                self.raw_model,
                {
                    "trainer": dataclasses.asdict(self.state),
                    "model": self.raw_model.state_dict(),
                    "optimizer": optimizer_state,
                    "scheduler": self.scheduler.state_dict(),
                    "data": data_states,
                    "world_size": self.world_size,
                },
            )
        del optimizer_state

        barrier()

    def load_checkpoint(self, path: Path) -> None:
        """
        Call before train(). Every rank loads, since each one steps its own optimizer
        """
        # CPU first: load_state_dict moves the optimizer state onto the parameters'
        # device, and the data state's buffer has to stay on the CPU for numpy
        state = torch.load(path / "resume.pt", map_location="cpu")

        if state["world_size"] != self.world_size:
            raise ValueError(
                f"{path} was saved with world_size {state['world_size']}, not "
                f"{self.world_size}; the data shards depend on it"
            )

        self.raw_model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        cast(Stateful, self.train_data).load_state_dict(state["data"][self.rank])
        self.state = TrainerState(**state["trainer"])

    def _throughput_metrics(self, tokens_per_second: float) -> dict[str, float]:
        """
        Model TFLOPS per GPU and MFU, from the global tokens per second. Every rank
        trains the same number of tokens, so one GPU's share is a 1 / world_size
        """
        if self.flops_per_token is None:
            return {}

        flops_per_gpu = tokens_per_second * self.flops_per_token / self.world_size
        metrics = {"train/tflops_per_gpu": flops_per_gpu / 1e12}
        if self.peak_flops is not None:
            metrics["train/mfu"] = flops_per_gpu / self.peak_flops
        return metrics

    def _run_hooks(self, event: str, metrics: dict[str, float]) -> list[str]:
        """
        Call event ("on_log" or "on_eval") on every hook, returning the stop reasons.
        Every hook runs, even after one asks to stop, so each sees every metric
        """
        reasons = []
        for hook in self.hooks:
            reason = getattr(hook, event)(self.state, metrics)
            if reason is not None:
                reasons.append(reason)
        return reasons

    def _sync_stop(self, stop: bool) -> bool:
        """
        Rank 0's decision, on every rank. Only rank 0 runs the hooks, and a rank that
        stopped alone would leave the others waiting in the next collective forever
        """
        flag = torch.tensor([float(stop)], device=self.device)
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(flag, src=0)
        return bool(flag.item())

    def _gather_data_stats(self) -> dict[str, float]:
        if self.data_stats is None:
            return {}

        stats = self.data_stats()
        keys = sorted(stats)
        # float64 holds token counts exactly up to 2^53
        values = torch.tensor(
            [float(stats[key]) for key in keys], dtype=torch.float64, device=self.device
        )
        all_reduce_sum(values)
        return dict(zip(keys, values.tolist(), strict=True))

    def _get_batch_samples(
        self,
        train_iter: Iterator[Batch],
        remaining_tokens: int,
    ) -> list[Batch]:
        """
        Samples batches from the train iterator until the remaining tokens equal or exceed 0.
        """
        batches: list[Batch] = []
        # Sample batches until we have enough tokens or run out of data
        for _ in range(self.cfg.grad_accum_steps):
            if remaining_tokens <= 0:
                break
            batch = next(train_iter, None)
            # A rank that runs dry would skip collectives the others wait on and hang
            # them, so fail loudly instead. Compile recipes with a small token margin
            if batch is None:
                raise RuntimeError(
                    f"rank {self.rank} ran out of data with {remaining_tokens} of its "
                    "tokens left; the recipe holds fewer tokens than --total-tokens"
                )
            batch_size = batch["input_ids"].shape[0]
            n_sequences = min(batch_size, remaining_tokens // self.cfg.seq_len)

            if n_sequences < batch_size:
                trimmed_batch: Batch = {
                    "input_ids": batch["input_ids"][:n_sequences],
                    "labels": batch["labels"][:n_sequences],
                    "position_ids": batch["position_ids"][:n_sequences],
                }
                batch = trimmed_batch
            batches.append(batch)
            remaining_tokens -= batch["input_ids"].numel()

        return batches
