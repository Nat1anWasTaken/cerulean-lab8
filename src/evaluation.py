"""
In-training evaluation with flock.eval: any flock suite or task, scored between steps.

An eval is named the way `flock eval run` names it, a key of flock's SUITES or TASKS
registry, with an optional split: `paloma` scores the registered suite as it is (Paloma's
test split), `paloma@val` the same tasks on the val split. The scoring is flock's own
(prepare_task once, score_prepared at every eval), so a test-split number here is the
number `flock eval run` gives for the same weights, up to the dtype and attention kernel
(see TrainingScorer).

The metrics are logged the way flock's own Trainer logs them, so Flock's leaderboard and
Evals pages can read a training run's evals as they read an eval run's:

    eval/<task>/<metric>      every metric of every task
    eval/suites/<suite>       every registered suite whose tasks were all scored
    macro/<suite>/<m>         ours: the unweighted mean of an unscored suite's member
                              suites (Paloma's 9-source macro bits per byte). Not under
                              eval/: Flock's leaderboard reads every eval/ key as a task or
                              suite score, and a key with no hash behind it marks the whole
                              row unverified

and the run's config gets a `validation` key with the task and suite hashes, the doc limit,
dtype and batch tokens behind them (FlockEvaluator.validation). A key names the task, not
its split: `paloma@val` logs the same keys as `paloma`, and only the hashes tell them apart.
"""

import dataclasses
import difflib
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast

import torch
from flock.eval.model import DEFAULT_BATCH_TOKENS, FlockCausalLM, ScoringModel
from flock.eval.results import TaskResult
from flock.eval.run import PreparedTask, prepare_task, score_prepared, score_suites
from flock.eval.tasks import SUITES, TASKS, PerplexityTask, Suite, Task
from flock.eval.tasks.suite import by_name
from transformers import PreTrainedModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import BaseModelOutputWithPast

from .attention import VARLEN_ATTENTION, packed_attention_kwargs
from .model import LlamaCausalLM
from .moe import routing_token_mask
from .trainer import EvaluationResult, autocast


@dataclass(frozen=True)
class EvalSpec:
    """
    One --eval: a registered flock suite or task, on its own split or on `split`
    """

    name: str
    split: str | None
    item: Task | Suite

    @property
    def label(self) -> str:
        """The name its metrics are logged under, eval/<label>/..."""
        return f"{self.name}@{self.split}" if self.split else self.name

    @property
    def tasks(self) -> tuple[Task, ...]:
        return self.item.tasks if isinstance(self.item, Suite) else (self.item,)


def parse_eval_spec(text: str) -> EvalSpec:
    """
    NAME or NAME@SPLIT, NAME a key of flock's SUITES or TASKS. Raises ValueError, naming
    the closest registered names for an unknown one
    """
    name, at, split = text.partition("@")
    registry: dict[str, Task | Suite] = {**TASKS, **SUITES}

    if name not in registry:
        close = difflib.get_close_matches(name, registry, n=5)
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        raise ValueError(
            f"--eval {text}: {name!r} is not a flock suite or task{hint} "
            "(flock.eval.tasks.SUITES and TASKS list them)"
        )
    if at and (not split or "@" in split):
        raise ValueError(f"--eval {text}: expected NAME or NAME@SPLIT")

    item = registry[name]
    return EvalSpec(name, split or None, with_split(item, split) if split else item)


def with_split(item: Task | Suite, split: str) -> Task | Suite:
    """
    The same suite or task, with every task scoring `split` of its dataset instead. The
    names, domains, windows and suite tree stay, so the scores average the same way. A
    multiple-choice task's few-shot examples are not moved
    """
    if isinstance(item, Suite):
        return dataclasses.replace(
            item, members=tuple(with_split(member, split) for member in item.members)
        )

    return dataclasses.replace(
        item, dataset=dataclasses.replace(item.dataset, split=split)
    )


def suite_metric(suite: Suite) -> str:
    """The metric a scored suite's score is, e.g. bits_per_byte for a Paloma source"""
    return suite.metric or suite.scale


class TrainingScorer(FlockCausalLM):
    """
    Our LlamaCausalLM, called the way flock's ScoringModel calls a transformers causal LM.
    It is a FlockCausalLM, flock's wrapper for models that aren't transformers ones, and
    keeps its device and dtype; only the config and the forward are ours.

    It runs our own forward, with the muP/CompleteP multipliers, so what is scored is the
    function the run trains, not an export of it. The forward stops at the readout hidden
    states (return_logits=False, as in training), and only the last logits_to_keep
    positions go through lm_head, which is all ScoringModel reads: [B, T, d] ->
    [B, keep, d] -> [B, keep, V]. It runs under bf16 autocast with the run's attention
    kernel, as training does, so its numbers differ slightly from flock's float32 + SDPA
    official run.

    It calls model.forward, not model(...): the in-place torch.compile only wraps
    __call__, and eval batches change shape with every padded width, so a compiled eval
    would recompile. The submodules' forward hooks (the 1/m_L branch scaling) still run
    """

    def __init__(self, model: LlamaCausalLM, max_length: int) -> None:
        super().__init__(model)
        self.llama = model
        # ScoringModel reads max_position_embeddings and the attention implementation
        # from here. With flash_attention_3 it pins no SDPA kernel, since none runs
        self.config = SimpleNamespace(
            max_position_embeddings=max_length,
            _attn_implementation=model.config._attn_implementation,
        )

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        use_cache: bool = False,
        logits_to_keep: int = 0,
    ) -> SimpleNamespace:
        rows, width = input_ids.shape
        padding_mask: torch.Tensor | None = attention_mask
        # The rows and their padding, for a router that selects per sequence (C1's
        # expert choice, when scored in its training-time mode); other routers ignore it
        token_mask = attention_mask.bool()
        varlen_kwargs: dict[str, torch.Tensor | int] = {}
        if self.llama.config._attn_implementation == VARLEN_ATTENTION:
            # varlen attention takes no padding mask, so pack the rows as training does,
            # each row's real tokens one document that sees no padding. flock left-pads,
            # with position_ids 0 at every padding position, which would make every
            # padding token a document of its own: thousands per batch on multiple-choice
            # tasks, more than cuDNN takes (b > REMAP_MAX_BATCH). So the boundaries come
            # from positions that number each row's padding 0, 1, ...: one document of
            # padding (whose outputs are never read) and one of real tokens per row.
            # RoPE still gets flock's position_ids
            padding = attention_mask == 0
            packing_positions = torch.where(
                padding, padding.cumsum(dim=1) - 1, position_ids
            )
            varlen_kwargs = packed_attention_kwargs(
                packing_positions.reshape(1, -1), width, input_ids.device
            )
            input_ids = input_ids.reshape(1, -1)
            position_ids = position_ids.reshape(1, -1)
            padding_mask = None

        with autocast(input_ids.device), routing_token_mask(self.llama, token_mask):
            output = self.llama.forward(
                input_ids=cast(torch.LongTensor, input_ids),
                attention_mask=padding_mask,
                position_ids=cast(torch.LongTensor, position_ids),
                use_cache=False,
                return_logits=False,
                **varlen_kwargs,
            )
            hidden = cast(BaseModelOutputWithPast, output).last_hidden_state
            assert hidden is not None
            hidden = hidden.reshape(rows, width, -1)
            if logits_to_keep:
                hidden = hidden[:, -logits_to_keep:]
            # lm_head is the tied embedding, with no bias
            logits = torch.nn.functional.linear(hidden, self.llama.lm_head.weight)

        return SimpleNamespace(logits=logits)


def task_cost(task: Task, limit: int | None) -> int:
    """
    Roughly how long a task takes to score: a perplexity task's UTF-8 bytes (its token
    count is about proportional to them), a multiple-choice task's doc count
    """
    if isinstance(task, PerplexityTask):
        return sum(len(doc.text.encode()) for doc in task.load(limit))

    docs, _ = task.load(limit)
    return len(docs)


def assign_tasks(costs: Sequence[int], world_size: int) -> list[int]:
    """
    Each task's rank: the costliest first, each to the rank with the least cost so far
    (LPT), ties to the earlier task and the lower rank, so the answer is deterministic
    """
    loads = [0] * world_size
    ranks = [0] * len(costs)

    for index in sorted(range(len(costs)), key=lambda index: (-costs[index], index)):
        rank = min(range(world_size), key=lambda rank: (loads[rank], rank))
        ranks[index] = rank
        loads[rank] += costs[index]

    return ranks


def spec_metrics(
    spec: EvalSpec, by_task: dict[str, dict[str, float]]
) -> dict[str, float]:
    """
    One eval's metrics keyed by its label, as score_models.py writes paloma_val.json
    (training logs leaderboard_metrics' keys instead). A task eval gives each of its
    metrics, eval/<label>/<metric>. A suite eval gives every scored suite in it,
    eval/<label>/<suite>/<metric>, and with macro_members the unweighted mean of those,
    eval/<label>/macro/<metric>, and how many it averages
    """
    prefix = f"eval/{spec.label}"
    item = spec.item

    if not isinstance(item, Suite):
        return {f"{prefix}/{key}": value for key, value in by_task[item.name].items()}

    metrics = {
        f"{prefix}/{suite.name}/{suite_metric(suite)}": suite.score(by_task)
        for suite in item.suites
        if suite.scored
    }

    members = macro_members(item)
    if members is not None:
        scores = [member.score(by_task) for member in members]
        macro = sum(scores) / len(scores)
        metrics[f"{prefix}/macro/{suite_metric(members[0])}"] = macro
        metrics[f"{prefix}/macro/members"] = len(scores)

    return metrics


def macro_members(suite: Suite) -> tuple[Suite, ...] | None:
    """
    The member suites a macro is the unweighted mean of: those of an unscored suite whose
    members are all scored suites on one metric (Paloma: a suite per source, and no score
    over all of them). None for any other suite
    """
    members = tuple(member for member in suite.members if isinstance(member, Suite))
    if (
        not suite.scored
        and members
        and len(members) == len(suite.members)
        and all(member.scored for member in members)
        and len({suite_metric(member) for member in members}) == 1
    ):
        return members
    return None


def leaderboard_metrics(
    specs: Iterable[EvalSpec],
    tasks: Mapping[str, TaskResult],
    suites: Iterable[Suite],
) -> tuple[dict[str, float], dict[str, object]]:
    """
    The eval/... metrics of scored `tasks`, keyed as flock's Trainer keys them (see the
    module docstring), and the run config's `validation` provenance without its dtype,
    limit and batch tokens. `suites` are scored with flock's score_suites, so a suite's
    score and hash are the ones `flock eval run` gives for the same task results
    """
    suite_results = score_suites(suites, tasks.values())
    metrics = {
        f"eval/{name}/{metric}": value
        for name, result in tasks.items()
        for metric, value in result.metrics.items()
    }
    scores: dict[str, float] = {}
    for suite in suite_results:
        if suite.score is not None:
            scores[suite.suite] = suite.score
            metrics[f"eval/suites/{suite.suite}"] = suite.score

    for spec in specs:
        members = macro_members(spec.item) if isinstance(spec.item, Suite) else None
        if members is not None:
            macro = sum(scores[member.name] for member in members) / len(members)
            metrics[f"macro/{spec.name}/{suite_metric(members[0])}"] = macro

    hashes = {
        "task_hashes": {name: result.task_hash for name, result in tasks.items()},
        "suite_members": {suite.suite: suite.members for suite in suite_results},
        "suite_hashes": {suite.suite: suite.suite_hash for suite in suite_results},
    }
    return metrics, hashes


class FlockEvaluator:
    """
    Scores flock suites and tasks with the training model, for eval/... during training.

    Each task is scored whole on one rank, and the ranks split the tasks: rank 0 costs
    them, assign_tasks balances them, and each rank prepares (loads and tokenizes) only
    its own, once, here. At each eval every rank scores its tasks and rank 0 gathers the
    per-task results, so every rank must call the evaluator, or the gather hangs. No task
    is split across ranks, so no number depends on the world size.

    Rank 0 then scores the registered suites whose tasks were all scored (as flock's
    Trainer picks them) and returns the metrics with the run config's `validation`
    provenance (see the module docstring)
    """

    def __init__(
        self,
        specs: Iterable[EvalSpec],
        model: LlamaCausalLM,
        tokenizer: PreTrainedTokenizerFast,
        max_length: int,
        limit: int | None = None,
        batch_tokens: int = DEFAULT_BATCH_TOKENS,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.specs = tuple(specs)
        labels = [spec.label for spec in self.specs]
        if not labels:
            raise ValueError("no eval given")
        if len(set(labels)) != len(labels):
            raise ValueError(f"--eval repeats an eval: {labels}")

        # Metrics are keyed by task name alone, so one name can't be scored on two splits
        # (paloma and paloma@val). Evals that share a task on one split score it once
        try:
            tasks: dict[str, Task] = by_name(
                task for spec in self.specs for task in spec.tasks
            )
        except ValueError as error:
            raise ValueError(
                f"--eval {' '.join(labels)}: {error}; eval/<task>/<metric> names a task, "
                "not its split, so give one split of it"
            ) from None
        for name, task in tasks.items():
            # Checked here, so the run fails at startup rather than at its first eval
            if isinstance(task, PerplexityTask) and task.window > max_length:
                raise ValueError(
                    f"--eval: {name} scores windows of {task.window} tokens, "
                    f"above the model's max_length {max_length} (--seq-len)"
                )

        # Every registered suite whose tasks are all scored, each after its members, as
        # flock's Trainer picks them. Only names are read from them, so a suite here is
        # the test split's and scores the val split's tasks of the same names alike
        suites: list[Suite] = []
        for suite in SUITES.values():
            if {task.name for task in suite.tasks} <= tasks.keys():
                suites.extend(suite.suites)
        self.suites = tuple(by_name(suites).values())

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.limit = limit
        self.batch_tokens = batch_tokens
        self.rank = rank
        self.world_size = world_size

        start = time.perf_counter()
        # Rank 0 loads every split first, so the other ranks then read them from the cache
        assignment: list[list[int] | None] = [None]
        if rank == 0:
            costs = [task_cost(task, limit) for task in tasks.values()]
            assignment[0] = assign_tasks(costs, world_size)
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(assignment, src=0)
        ranks = assignment[0]
        assert ranks is not None

        scorer = self.scoring_model(model)
        # In suite order, so the tasks of one split load it once (flock caches one split)
        self.prepared: dict[str, PreparedTask] = {
            name: prepare_task(scorer, task, limit)
            for (name, task), task_rank in zip(tasks.items(), ranks, strict=True)
            if task_rank == rank
        }

        if rank == 0:
            print(
                f"eval: {', '.join(labels)}: {len(tasks)} tasks on {world_size} "
                f"rank(s), {len(self.prepared)} on rank 0, prepared in "
                f"{time.perf_counter() - start:.1f} s"
            )

    def scoring_model(self, model: LlamaCausalLM) -> ScoringModel:
        # Always this tokenizer object: prepared tasks are tied to it by identity
        return ScoringModel(
            TrainingScorer(model, self.max_length),
            self.tokenizer,
            name="training model",
            max_length=self.max_length,
            batch_tokens=self.batch_tokens,
        )

    def __call__(self, model: PreTrainedModel) -> EvaluationResult:
        # TrainingScorer runs our forward (return_logits=False); a stock HF model has none
        if not isinstance(model, LlamaCausalLM):
            raise TypeError(f"FlockEvaluator scores a LlamaCausalLM, got {type(model)}")
        start = time.perf_counter()
        scorer = self.scoring_model(model)
        # In eval mode, as a model is scored after training: a module that behaves
        # differently at inference (e.g. an expert-choice router) does so here too.
        # Training mode comes back after, before the next compiled training forward
        was_training = model.training
        model.eval()
        try:
            # Whole TaskResults, not only their metrics: the suites' scores and hashes
            # are built from the tasks' hashes
            local = {
                name: score_prepared(scorer, prepared)
                for name, prepared in self.prepared.items()
            }
        finally:
            model.train(was_training)
        local_seconds = time.perf_counter() - start

        parts: list[tuple[dict[str, TaskResult], float]] = [(local, local_seconds)]
        if torch.distributed.is_initialized():
            gathered: list[object] | None = (
                [None] * self.world_size if self.rank == 0 else None
            )
            torch.distributed.gather_object((local, local_seconds), gathered, dst=0)
            parts = gathered or []  # ty: ignore[invalid-assignment]

        if self.rank != 0:
            return EvaluationResult(metrics={})

        results = {name: result for part, _ in parts for name, result in part.items()}
        metrics, hashes = leaderboard_metrics(self.specs, results, self.suites)
        validation: dict[str, object] = {
            **hashes,
            "limit": self.limit,
            # The dtype the forward runs in: bf16 autocast on CUDA (TrainingScorer)
            "dtype": "bfloat16" if model.device.type == "cuda" else "float32",
            "batch_tokens": self.batch_tokens,
        }

        # Not under eval/: Flock reads every eval/ key of a training run as a score. The
        # slowest rank sets the eval's cost; the fastest shows how even the split is
        rank_seconds = [seconds for _, seconds in parts]
        metrics["eval_time/seconds"] = time.perf_counter() - start
        metrics["eval_time/rank_seconds_min"] = min(rank_seconds)
        metrics["eval_time/rank_seconds_max"] = max(rank_seconds)
        return EvaluationResult(metrics=metrics, validation=validation)
