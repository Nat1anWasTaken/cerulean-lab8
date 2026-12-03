"""
Held-out LM loss: the training loss on a fixed set of documents no training recipe
selects, in-loop (train.py --heldout) and for any checkpoint (src/eval_heldout.py).

The set is a version 3 recipe compiled with dolma_v1_7_weighted --exclude-recipes
(DEFAULT_RECIPE: fit-code5's mixture weights, ~40M tokens, disjoint from every recipe
of regmix/fit-a and regmix/mixtures-a). The downstream bpb suites could not separate
Stage 1's routers (seed SD 0.011 bpb); LM loss on 41.8M held-out tokens did (seed SD
0.0015 nats), so this is the eval for comparing training runs on one data mix.

Data. Every document is encoded as training encodes it ([BOS, text, EOS]), the
documents of each source laid end to end in recipe order and packed by the training
packer (TokenPacker) into rows of seq_len tokens, a source's last partial row dropped.
So a row holds one source only, and its documents are cut and position-reset exactly
as training cuts them. The rows depend only on the recipe, the tokenizer and seq_len,
never on the world size: rank r scores rows r, r + W, r + 2W, ... Loading is split
too (rank r reads and encodes documents r, r + W, ...), then every rank gathers the
whole set's tokens, once, at startup.

Math. Each batch of rows goes through the training forward (trainer.forward_batch:
bf16 autocast, the run's attention kernel, documents packed as in training) and each
row through the training loss (LinearCrossEntropySum: bf16 lm_head, fp32 logsumexp),
row by row so every row's nats land on its source. Per source, nats, predicted tokens
and their UTF-8 bytes are summed in float64 and all-reduced (one all-reduce), so

    loss = sum nats / sum predicted tokens                      (nats per token)
    bpb  = sum nats / (ln 2 * sum UTF-8 bytes of predicted tokens)

over all sources (the mixture, weighted as the recipe is) and per source. A predicted
token is a label that is not -100: every token but a row's or document's first, EOS
included (0 bytes, as BOS). Only the order of float64 sums depends on the world size
and batch, so 4 and 8 GPUs agree to float rounding.

The model runs in eval mode, and through model.forward, not the torch.compile'd
__call__: eval batches would add compiled variants (no_grad, eval mode) to the ones
training uses, and the recompile limit is sized for training's. Its mode is restored
afterwards. Nothing here touches the training data, RNG or optimizer, and the only
collectives are at startup and in each eval call.

Contamination guard: check_disjoint compares the training recipe's and the held-out
recipe's documents by (dataset, version, fragment, row) and raises on any overlap.
"""

import dataclasses
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from .attention import uses_varlen_attention
from .documents import encode_documents, take_texts
from .loss import IGNORE_INDEX, CausalLMLossSum
from .recipe.cache import localize_recipe
from .recipe.recipe import (
    FragmentSelection,
    Recipe,
    load_recipe,
    read_selection,
    read_selections_sha256,
    row_addresses,
)
from .recipe_loader import TokenPacker
from .tokenizer import open_dataset
from .trainer import EvaluationResult, Evaluator, forward_batch

DEFAULT_RECIPE = "s3://mix-and-match/recipes/regmix/fit-a/fit-code5-heldout-40m-v1"

# Metric names: <PREFIX>/loss, <PREFIX>/bpb, <PREFIX>/<source>/loss, .../bpb. Not under
# eval/: Flock's leaderboard reads every eval/ key of a training run as a flock task or
# suite score, and one with no hash in the run's validation record marks the whole row
# unverified (src/evaluation.py), so these stay outside it, as macro/... does
PREFIX = "heldout"

# Threads reading selection files in check_disjoint
CHECK_WORKERS = 32

# Documents per Lance take while loading
TAKE_DOCUMENTS = 1024


def byte_lengths(tokenizer: PreTrainedTokenizerFast) -> numpy.ndarray:
    """
    The UTF-8 bytes each token id stands for. Llama 3's tokenizer is byte-level BPE:
    each character of a vocabulary entry is one byte (GPT-2's bytes_to_unicode), so an
    entry's length is its byte count. Special tokens (BOS, EOS, ...) stand for none
    """
    table = numpy.zeros(len(tokenizer), dtype=numpy.int64)
    special = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)

    for token, index in tokenizer.get_vocab().items():
        if index not in special:
            table[index] = len(token)

    return table


@dataclass(frozen=True)
class DocumentRef:
    """Where one held-out document is: its source, dataset and Lance row address"""

    source: int
    dataset: str
    version: int
    text_column: str
    address: int


def document_refs(recipe: Recipe) -> tuple[list[str], list[DocumentRef]]:
    """
    The held-out recipe's sources (sorted) and its documents in canonical order:
    by source, then in recipe order (phase, cursor, fragment, row). Repeat cursors
    would score a document twice, so they are refused
    """
    sources = recipe.sources()
    refs: list[DocumentRef] = []

    for index, source in enumerate(sources):
        for phase in recipe.phases:
            for cursor in phase.cursors:
                if cursor.source != source:
                    continue
                if cursor.repeat:
                    raise ValueError(
                        f"held-out recipe {recipe.uri}: cursor {phase.name}/"
                        f"{cursor.name} repeats documents"
                    )
                for fragment in cursor.fragments:
                    rows = read_selection(recipe, fragment)
                    addresses = row_addresses(fragment.fragment_id, rows)
                    refs.extend(
                        DocumentRef(
                            index,
                            cursor.dataset,
                            cursor.dataset_version,
                            cursor.text_column,
                            int(address),
                        )
                        for address in addresses.tolist()
                    )

    return sources, refs


def encode_refs(
    refs: Sequence[DocumentRef], tokenizer: PreTrainedTokenizerFast
) -> tuple[list[numpy.ndarray], int]:
    """
    Each document's tokens as training encodes it, in order (an empty or null text
    gives an empty array, as training skips it), and how many documents' summed token
    bytes differ from their text's UTF-8 bytes (a check of byte_lengths)
    """
    table = byte_lengths(tokenizer)
    datasets: dict[tuple[str, int], Any] = {}
    out: list[numpy.ndarray] = [numpy.empty(0, numpy.int32)] * len(refs)
    mismatched = 0

    for start in range(0, len(refs), TAKE_DOCUMENTS):
        part = refs[start : start + TAKE_DOCUMENTS]
        texts: list[str | None] = [None] * len(part)
        groups: dict[tuple[str, int, str], list[int]] = {}

        for index, ref in enumerate(part):
            groups.setdefault((ref.dataset, ref.version, ref.text_column), []).append(
                index
            )

        for (dataset, version, column), indices in groups.items():
            if (dataset, version) not in datasets:
                datasets[dataset, version] = open_dataset(dataset, version)
            addresses = numpy.array([part[i].address for i in indices], numpy.uint64)
            taken = take_texts(datasets[dataset, version], addresses, column)
            for index, text in zip(indices, taken, strict=True):
                texts[index] = text

        kept = [index for index, text in enumerate(texts) if text]
        encoded = encode_documents(tokenizer, [texts[i] for i in kept])  # type: ignore[misc]

        for index, tokens in zip(kept, encoded, strict=True):
            out[start + index] = tokens
            text = texts[index]
            assert text is not None
            if int(table[tokens].sum()) != len(text.encode()):
                mismatched += 1

    return out, mismatched


@dataclass
class HeldoutRows:
    """
    One rank's share of the packed held-out rows, on the CPU. Rows are [R, seq_len];
    source, tokens and bytes are per row: the row's source index, its predicted tokens
    (labels other than -100 after the shift) and their UTF-8 bytes
    """

    input_ids: torch.Tensor
    labels: torch.Tensor
    position_ids: torch.Tensor
    source: torch.Tensor
    tokens: torch.Tensor
    bytes: torch.Tensor

    @property
    def rows(self) -> int:
        return int(self.input_ids.shape[0])


def pack_rows(
    documents: Sequence[numpy.ndarray],
    sources: Sequence[int],
    num_sources: int,
    seq_len: int,
    byte_table: numpy.ndarray,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[HeldoutRows, dict[str, int]]:
    """
    The rows of the set, in canonical order: each source's documents (given in
    canonical order) packed by TokenPacker, its last partial row dropped. Empty
    documents (no text) are skipped, as training skips them. Of rows numbered 0, 1, ...
    over all sources, keeps rank's: rank, rank + world_size, ..., the same rows on any
    number of ranks. Also returns the whole set's rows, tokens and bytes
    """
    parts: list[dict[str, torch.Tensor]] = []
    source_of = numpy.asarray(sources)
    totals = {"rows": 0, "tokens": 0, "bytes": 0}

    for source in range(num_sources):
        mine = [documents[i] for i in numpy.flatnonzero(source_of == source)]
        mine = [tokens for tokens in mine if tokens.size]
        packer = TokenPacker(seq_len)
        if mine:
            packer.add(
                numpy.concatenate(mine),
                numpy.array([tokens.size for tokens in mine], numpy.int64),
            )
        rows = packer.rows_available()
        if rows == 0:
            continue
        batch = packer.take(rows)
        # What LinearCrossEntropySum scores: position t predicts label t + 1
        targets = torch.nn.functional.pad(
            batch["labels"][:, 1:], (0, 1), value=IGNORE_INDEX
        )
        predicted = targets != IGNORE_INDEX
        target_bytes = torch.from_numpy(byte_table)[targets.clamp(min=0)]
        part = {
            **batch,
            "source": torch.full((rows,), source, dtype=torch.int64),
            "tokens": predicted.sum(dim=1),
            "bytes": torch.where(predicted, target_bytes, 0).sum(dim=1),
        }
        # This source's rows are numbered from totals["rows"] on
        first = (rank - totals["rows"]) % world_size
        parts.append(
            {key: value[first::world_size].clone() for key, value in part.items()}
        )
        totals["rows"] += rows
        totals["tokens"] += int(part["tokens"].sum())
        totals["bytes"] += int(part["bytes"].sum())
        del batch, part, targets, predicted, target_bytes

    if not totals["rows"]:
        raise ValueError(f"the held-out set fills no row of {seq_len} tokens")

    rows = HeldoutRows(
        **{key: torch.cat([part[key] for part in parts]) for key in parts[0]}
    )
    return rows, totals


def load_rows(
    recipe: Recipe,
    tokenizer: PreTrainedTokenizerFast,
    seq_len: int,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[list[str], HeldoutRows, dict[str, object]]:
    """
    The held-out sources and this rank's rows. Every rank reads and encodes a 1 /
    world_size of the documents, and all gather the rest, so the packing (and every
    row) is the same on any number of ranks. Returns stats for the run config too
    """
    start = time.perf_counter()
    sources, refs = document_refs(recipe)
    mine = list(range(rank, len(refs), world_size))
    tokens, mismatched = encode_refs([refs[i] for i in mine], tokenizer)
    local = (mine, tokens, mismatched)

    if torch.distributed.is_initialized() and world_size > 1:
        gathered: list[Any] = [None] * world_size
        torch.distributed.all_gather_object(gathered, local)
    else:
        gathered = [local]

    documents: list[numpy.ndarray] = [numpy.empty(0, numpy.int32)] * len(refs)
    mismatched = 0
    for indices, encoded, bad in gathered:
        mismatched += bad
        for index, document in zip(indices, encoded, strict=True):
            documents[index] = document
    del gathered, local, tokens

    rows, totals = pack_rows(
        documents,
        [ref.source for ref in refs],
        len(sources),
        seq_len,
        byte_lengths(tokenizer),
        rank,
        world_size,
    )
    stats: dict[str, object] = {
        "documents": len(refs),
        "documents_skipped": sum(1 for document in documents if not document.size),
        "byte_table_mismatched_documents": mismatched,
        **totals,
        "seconds": time.perf_counter() - start,
    }
    return sources, rows, stats


def check_disjoint(train: Recipe, heldout: Recipe) -> dict[str, int]:
    """
    Documents the two recipes share, per dataset: (dataset, version, fragment) keys
    compared by row with numpy.isin. Empty when disjoint. Datasets only one recipe
    reads can share nothing. A dataset both read at different versions is an error:
    its row addresses can't be compared
    """

    def fragments(
        recipe: Recipe,
    ) -> dict[tuple[str, int, int], list[FragmentSelection]]:
        found: dict[tuple[str, int, int], list[FragmentSelection]] = {}
        for phase in recipe.phases:
            for cursor in phase.cursors:
                for fragment in cursor.fragments:
                    key = (cursor.dataset, cursor.dataset_version, fragment.fragment_id)
                    found.setdefault(key, []).append(fragment)
        return found

    train_keys, heldout_keys = fragments(train), fragments(heldout)
    train_versions = {(dataset, version) for dataset, version, _ in train_keys}
    for dataset, version, _ in heldout_keys:
        for train_dataset, train_version in train_versions:
            if dataset == train_dataset and version != train_version:
                raise ValueError(
                    f"{dataset} is at version {train_version} in {train.uri} and "
                    f"{version} in {heldout.uri}: their documents can't be compared"
                )

    def overlap(key: tuple[str, int, int]) -> int:
        train_rows = numpy.concatenate(
            [read_selection(train, fragment) for fragment in train_keys[key]]
        )
        heldout_rows = numpy.concatenate(
            [read_selection(heldout, fragment) for fragment in heldout_keys[key]]
        )
        return int(numpy.isin(heldout_rows, train_rows).sum())

    # Thousands of small selection files: read them in parallel (file reads and
    # numpy release the GIL), or a 30B recipe's check takes minutes
    keys = sorted(train_keys.keys() & heldout_keys.keys())
    with ThreadPoolExecutor(max_workers=CHECK_WORKERS) as pool:
        counts = list(pool.map(overlap, keys))

    shared: dict[str, int] = {}
    for key, count in zip(keys, counts, strict=True):
        if count:
            shared[key[0]] = shared.get(key[0], 0) + count

    return shared


def guard_disjoint(train: Recipe, heldout: Recipe, rank: int = 0) -> None:
    """
    check_disjoint on rank 0, its verdict on every rank: raises on all of them if the
    recipes share any document, so no rank goes on alone to the next collective
    """
    # (error message or None, shared documents per dataset)
    verdict: list[tuple[str | None, dict[str, int]] | None] = [None]
    if rank == 0:
        try:
            verdict[0] = (None, check_disjoint(train, heldout))
        except Exception as error:  # noqa: BLE001 -- passed on to every rank
            verdict[0] = (f"{type(error).__name__}: {error}", {})
    if torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(verdict, src=0)

    assert verdict[0] is not None
    error, shared = verdict[0]
    if error is not None:
        raise RuntimeError(f"held-out contamination check failed: {error}")
    if shared:
        raise RuntimeError(
            f"training recipe {train.uri} selects documents of held-out recipe "
            f"{heldout.uri}, so its held-out loss would be contaminated: {shared}"
        )


def metrics_from_sums(
    sources: Sequence[str], sums: numpy.ndarray, prefix: str = PREFIX
) -> dict[str, float]:
    """
    The metrics from per-source [nats, tokens, bytes] sums, shape [sources, 3]
    """
    metrics: dict[str, float] = {}
    total = sums.sum(axis=0)
    for name, (nats, tokens, nbytes) in [("", total), *zip(sources, sums, strict=True)]:
        if tokens == 0:
            continue
        key = f"{prefix}/{name}/" if name else f"{prefix}/"
        metrics[f"{key}loss"] = float(nats / tokens)
        metrics[f"{key}bpb"] = float(nats / (math.log(2) * nbytes))
    return metrics


class HeldoutEvaluator:
    """
    The held-out loss with the training forward and loss, on every rank's share of
    the rows (see the module docstring). Every rank must call it: the sums meet in an
    all-reduce
    """

    def __init__(
        self,
        recipe: Recipe,
        tokenizer: PreTrainedTokenizerFast,
        seq_len: int,
        loss_fn: CausalLMLossSum,
        batch_rows: int,
        device: torch.device,
        rank: int = 0,
        world_size: int = 1,
        recipe_uri: str | None = None,
    ) -> None:
        if batch_rows <= 0:
            raise ValueError("batch_rows must be greater than 0")
        self.loss_fn = loss_fn
        self.batch_rows = batch_rows
        self.device = device
        self.rank = rank
        self.sources, self.rows, stats = load_rows(
            recipe, tokenizer, seq_len, rank, world_size
        )
        self.selections_sha256 = (recipe.compiler or {}).get("selections_sha256")
        # Where the set came from, for the run config
        self.config: dict[str, object] = {
            "recipe": recipe_uri or recipe.uri,
            "selections_sha256": self.selections_sha256,
            "seq_len": seq_len,
            "sources": list(self.sources),
            **stats,
        }
        if rank == 0:
            print(
                f"heldout: {stats['tokens']:,} predicted tokens in {stats['rows']:,} "
                f"rows of {seq_len} from {stats['documents']:,} documents, "
                f"{len(self.sources)} sources, loaded in {stats['seconds']:.1f} s",
                flush=True,
            )

    @torch.no_grad()
    def sums(
        self, model: PreTrainedModel, forward: Callable[..., Any] | None = None
    ) -> numpy.ndarray:
        """
        This rank's [sources, 3] float64 sums of nats, predicted tokens and bytes,
        all-reduced over the ranks
        """
        varlen = uses_varlen_attention(model.config)
        weight = model.get_output_embeddings().weight
        training = model.training
        model.eval()
        rows = self.rows
        nats = torch.zeros(rows.rows, dtype=torch.float64, device=self.device)

        try:
            for start in range(0, rows.rows, self.batch_rows):
                stop = min(start + self.batch_rows, rows.rows)
                batch = {
                    "input_ids": rows.input_ids[start:stop],
                    "labels": rows.labels[start:stop],
                    "position_ids": rows.position_ids[start:stop],
                }
                hidden, labels = forward_batch(
                    forward or model.forward,  # type: ignore[arg-type]
                    batch,  # type: ignore[arg-type]
                    self.device,
                    varlen,
                )
                count, seq_len = stop - start, rows.input_ids.shape[1]
                hidden = hidden.reshape(count, seq_len, -1)
                labels = labels.reshape(count, seq_len)
                for row in range(count):
                    loss = self.loss_fn(
                        hidden[row : row + 1], weight, labels[row : row + 1]
                    )
                    nats[start + row] = loss.loss_sum
                del hidden, labels
        finally:
            model.train(training)

        sums = torch.zeros(
            len(self.sources), 3, dtype=torch.float64, device=self.device
        )
        sums[:, 0].index_add_(0, rows.source.to(self.device), nats)
        sums[:, 1].index_add_(
            0, rows.source.to(self.device), rows.tokens.to(self.device).double()
        )
        sums[:, 2].index_add_(
            0, rows.source.to(self.device), rows.bytes.to(self.device).double()
        )
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums, op=torch.distributed.ReduceOp.SUM)
        return sums.cpu().numpy()

    def __call__(self, model: PreTrainedModel) -> EvaluationResult:
        start = time.perf_counter()
        sums = self.sums(model)
        if self.rank != 0:
            return EvaluationResult(metrics={})
        metrics = metrics_from_sums(self.sources, sums)
        # Not under eval/, like FlockEvaluator's eval_time/...
        metrics["eval_time/heldout_seconds"] = time.perf_counter() - start
        return EvaluationResult(metrics=metrics)


class Evaluators:
    """
    Several evaluators as one, called in order, their metrics merged. Only one may
    return a validation record (the Flock evaluator's)
    """

    def __init__(self, evaluators: Sequence[Evaluator]) -> None:
        self.evaluators = list(evaluators)

    def __call__(self, model: PreTrainedModel) -> EvaluationResult:
        metrics: dict[str, float] = {}
        validation: dict[str, object] | None = None
        for evaluator in self.evaluators:
            result = evaluator(model)
            metrics.update(result.metrics)
            if result.validation is not None:
                if validation is not None:
                    raise ValueError("two evaluators returned a validation record")
                validation = result.validation
        return EvaluationResult(metrics=metrics, validation=validation)


def verify_recipe(recipe: Recipe) -> str:
    """
    Recomputes the held-out recipe's selections_sha256 from its selection files and
    checks it against the one recipe.json records. Returns it
    """
    recorded = (recipe.compiler or {}).get("selections_sha256")
    if recorded is None:
        raise ValueError(f"{recipe.uri} records no selections_sha256")
    actual = read_selections_sha256(recipe)
    if actual != recorded:
        raise ValueError(
            f"{recipe.uri}: selections hash to {actual}, recipe.json says {recorded}"
        )
    return actual


def load_heldout_recipe(uri: str, cache: Path | None = None) -> tuple[Recipe, Recipe]:
    """
    The held-out recipe twice, its selections_sha256 checked: named keeps the
    datasets' own (S3) names, which the hash and the contamination check compare, and
    readable reads its datasets from cache. Both read their selections from cache
    when given (src.recipe.cache must have copied the recipe there)
    """
    recipe = load_recipe(uri)
    if cache is None:
        verify_recipe(recipe)
        return recipe, recipe

    readable = localize_recipe(recipe, cache)
    named = dataclasses.replace(recipe, uri=readable.uri)
    verify_recipe(named)
    return named, readable
