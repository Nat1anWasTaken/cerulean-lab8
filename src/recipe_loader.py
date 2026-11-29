"""
The training data of a version 3 recipe (src/recipe/recipe.py): documents read from the
recipe's Lance datasets, tokenized in DataLoader worker processes, packed into rows and
batched on the main process.

    ChunkSampler        main process: which documents this rank trains on, in order,
                        as chunks of CHUNK_DOCUMENTS row addresses
    ChunkTokenizer      worker processes: a chunk's text taken from Lance, encoded
    torch DataLoader    runs ChunkTokenizer on its workers, returning the chunks in the
                        sampler's order (in_order=True) whatever the worker count
    RecipeDataLoader    main process: packs the chunks' documents into rows and rows
                        into Batches, and holds the position for checkpoints

Order. Inside a phase every document is equally likely at every position: the phase's
documents, all cursors together, go through one uniform random permutation drawn from
(recipe seed, phase). It is the same distribution RecipeTokenStream (version 2) drew one
document at a time, picking a cursor with probability proportional to its remaining
documents and then the cursor's next document: drawing without replacement in
proportion to what is left is a uniform shuffle of the multiset. So every cursor still
drains at the same relative rate and the token mix holds through the phase. One
permutation is vectorized, though, where a draw per document in Python would cost every
rank world_size times its own share of documents.

Document g of the permutation belongs to rank g % world_size, so the order does not
depend on the rank count, and each rank takes only its own documents' text.

The workers are stateless: chunk i is the same tokens on any worker. So a checkpoint
only needs the phase, the number of chunks consumed, the packer's leftover tokens and
the stats counters; the DataLoader's prefetch never enters the state, since a resumed
run simply asks the sampler for chunks from that position on.
"""

import dataclasses
import os
from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy
import torch
from lance import LanceDataset
from torch.utils.data import DataLoader, Dataset, Sampler

from .data import Batch, TokenArray
from .documents import encode_documents, limit_lance_threads, take_texts
from .recipe.recipe import Recipe, read_selection, row_addresses
from .tokenizer import load_tokenizer, open_dataset

# Documents per chunk: one take + one encode on a worker. About 250k tokens at Dolma's
# ~1k tokens per document, large enough that the per-chunk overhead (pickling, a take
# call) is small, small enough that the first batch comes fast
CHUNK_DOCUMENTS = 256

# Third entry of the RNG seed, so the phase permutation never shares a stream with the
# version 2 seeds (cursor 0, mixing 1)
PERMUTATION_STREAM = 2

# Threads of each of Lance's pools in a worker (see documents.limit_lance_threads)
LANCE_THREADS = 2


class ChunkRequest(NamedTuple):
    phase: int
    chunk: int
    # Cursor of each document, as an index into the phase's cursors
    cursors: numpy.ndarray
    # Lance _rowaddr of each document
    addresses: numpy.ndarray


class Chunk(NamedTuple):
    phase: int
    chunk: int
    # The chunk's documents, concatenated, and each one's length and cursor. Documents
    # with no text are dropped here and counted in skipped
    tokens: TokenArray
    lengths: numpy.ndarray
    cursors: numpy.ndarray
    skipped: int


@dataclasses.dataclass
class PhasePlan:
    """
    This rank's documents of one phase in training order, as indices into the phase's
    documents, plus what maps an index to its row address: every cursor's selections
    concatenated in recipe order, and where each fragment starts in that concatenation
    """

    documents: numpy.ndarray
    rows: numpy.ndarray
    fragment_starts: numpy.ndarray
    fragment_ids: numpy.ndarray
    fragment_cursors: numpy.ndarray

    @property
    def chunks(self) -> int:
        return -(-self.documents.size // CHUNK_DOCUMENTS)

    def request(self, phase: int, chunk: int) -> ChunkRequest:
        documents = self.documents[
            chunk * CHUNK_DOCUMENTS : (chunk + 1) * CHUNK_DOCUMENTS
        ]
        fragment = numpy.searchsorted(self.fragment_starts, documents, side="right") - 1
        addresses = numpy.empty(documents.size, dtype=numpy.uint64)

        for index in numpy.unique(fragment):
            mine = fragment == index
            addresses[mine] = row_addresses(
                int(self.fragment_ids[index]), self.rows[documents[mine]]
            )

        return ChunkRequest(phase, chunk, self.fragment_cursors[fragment], addresses)


def plan_phase(
    recipe: Recipe, phase_index: int, rank: int, world_size: int
) -> PhasePlan:
    phase = recipe.phases[phase_index]
    rows: list[numpy.ndarray] = []
    fragment_ids: list[int] = []
    fragment_cursors: list[int] = []

    for cursor_index, cursor in enumerate(phase.cursors):
        for fragment in cursor.fragments:
            rows.append(read_selection(recipe, fragment))
            fragment_ids.append(fragment.fragment_id)
            fragment_cursors.append(cursor_index)

    sizes = numpy.array([part.size for part in rows], dtype=numpy.int64)
    fragment_starts = numpy.zeros(sizes.size, dtype=numpy.int64)
    numpy.cumsum(sizes[:-1], out=fragment_starts[1:])
    total = int(sizes.sum())

    if total != phase.documents or total >= 2**32:
        raise ValueError(
            f"phase {phase.name} has {total} documents in its selections, recipe.json "
            f"says {phase.documents} (and at most 2^32 fit a uint32 index)"
        )

    random_generator = numpy.random.default_rng(
        [recipe.seed, phase_index, PERMUTATION_STREAM]
    )
    order = random_generator.permutation(numpy.arange(total, dtype=numpy.uint32))
    # A copy, so the full permutation is freed once this rank has its share
    documents = order[rank::world_size].copy()
    del order

    return PhasePlan(
        documents=documents,
        rows=numpy.concatenate(rows),
        fragment_starts=fragment_starts,
        fragment_ids=numpy.array(fragment_ids, dtype=numpy.int64),
        fragment_cursors=numpy.array(fragment_cursors, dtype=numpy.int16),
    )


class ChunkSampler(Sampler[ChunkRequest]):
    """
    This rank's chunks from (phase, chunk) on, phase after phase. Runs on the main
    process; DataLoader sends each request to a worker
    """

    def __init__(
        self, recipe: Recipe, rank: int, world_size: int, phase: int, chunk: int
    ) -> None:
        self.recipe = recipe
        self.rank = rank
        self.world_size = world_size
        self.phase = phase
        self.chunk = chunk

    def __iter__(self) -> Iterator[ChunkRequest]:
        chunk = self.chunk

        for phase_index in range(self.phase, len(self.recipe.phases)):
            plan = plan_phase(self.recipe, phase_index, self.rank, self.world_size)

            for index in range(chunk, plan.chunks):
                yield plan.request(phase_index, index)

            # Later phases start from their first chunk
            chunk = 0


class ChunkTokenizer(Dataset[Chunk]):
    """
    Takes a chunk's text and encodes it, on a worker. Pickled to each worker before it
    opens anything, so the datasets and the tokenizer are opened lazily, once per worker
    """

    def __init__(self, recipe: Recipe) -> None:
        self.recipe = recipe
        self._tokenizer = None
        self._datasets: dict[tuple[str, int], LanceDataset] = {}

    def __getitem__(self, request: ChunkRequest) -> Chunk:  # type: ignore[override]
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(self.recipe.tokenizer)

        phase = self.recipe.phases[request.phase]
        texts: list[str | None] = [None] * request.addresses.size

        # One take per cursor: each reads its own dataset (or text column)
        for cursor_index in numpy.unique(request.cursors):
            cursor = phase.cursors[int(cursor_index)]
            positions = numpy.flatnonzero(request.cursors == cursor_index)
            dataset = self._dataset(cursor.dataset, cursor.dataset_version)
            taken = take_texts(
                dataset, request.addresses[positions], cursor.text_column
            )

            for position, text in zip(positions.tolist(), taken, strict=True):
                texts[position] = text

        kept = [index for index, text in enumerate(texts) if text]
        documents = encode_documents(self._tokenizer, [texts[i] for i in kept])
        lengths = numpy.array([document.size for document in documents], numpy.int64)
        tokens = (
            numpy.concatenate(documents) if documents else numpy.empty(0, numpy.int32)
        )

        return Chunk(
            phase=request.phase,
            chunk=request.chunk,
            tokens=tokens,
            lengths=lengths,
            cursors=request.cursors[kept],
            skipped=len(texts) - len(kept),
        )

    def _dataset(self, uri: str, version: int) -> LanceDataset:
        key = (uri, version)

        if key not in self._datasets:
            self._datasets[key] = open_dataset(uri, version)

        return self._datasets[key]


def keep_as_is(chunk: Chunk) -> Chunk:
    """
    DataLoader's collate_fn. The default would turn the chunk's ndarrays into tensors,
    which the packer only turns back
    """
    return chunk


def _worker_init(worker_id: int) -> None:
    # One worker per core: tokenizer threads on top would oversubscribe the CPUs
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Before the worker opens its first dataset. A take of 256 rows from local files
    # needs only a few threads
    limit_lance_threads(LANCE_THREADS)


class TokenPacker:
    """
    Documents laid end to end and cut into rows of exactly seq_len tokens, no
    padding. position_ids restart at 0 at every document and every row, so a
    document cut by a row boundary goes on in the next row with its positions starting
    again at 0; labels are -100 wherever position_ids is 0, so no token is predicted
    across a document or row boundary
    """

    def __init__(self, seq_len: int) -> None:
        if seq_len <= 0:
            raise ValueError("seq_len must be greater than 0")

        self.seq_len = seq_len
        # Tokens not yet in a row, and the lengths of the documents they belong to (the
        # first one's remainder, if a row cut it)
        self.buffer: TokenArray = numpy.empty(0, dtype=numpy.int32)
        self.segments = numpy.empty(0, dtype=numpy.int64)

    def add(self, tokens: TokenArray, lengths: numpy.ndarray) -> None:
        self.buffer = numpy.concatenate([self.buffer, tokens])
        self.segments = numpy.concatenate([self.segments, lengths])

    def rows_available(self) -> int:
        return self.buffer.size // self.seq_len

    def take(self, rows: int) -> Batch:
        """
        The next rows rows as a Batch, each field [rows, seq_len]
        """
        size = rows * self.seq_len

        if size > self.buffer.size:
            raise ValueError(
                f"{rows} rows asked for, {self.rows_available()} available"
            )

        flat = self.buffer[:size]

        # Each position counts from the last document start or row start before it
        ends = numpy.cumsum(self.segments)
        starts = ends - self.segments
        reset = numpy.zeros(size, dtype=bool)
        reset[starts[starts < size]] = True
        reset[:: self.seq_len] = True
        index = numpy.arange(size, dtype=numpy.int64)
        positions = index - numpy.maximum.accumulate(numpy.where(reset, index, 0))

        # Drop the documents this batch used up, shorten the one it cut
        used = int(numpy.searchsorted(ends, size, side="right"))
        remainder = self.segments[used:].copy()
        if remainder.size and used < ends.size and starts[used] < size:
            remainder[0] = ends[used] - size

        self.buffer = self.buffer[size:]
        self.segments = remainder

        input_ids = torch.from_numpy(flat.reshape(rows, self.seq_len)).long()
        position_ids = torch.from_numpy(positions.reshape(rows, self.seq_len))
        labels = input_ids.clone()
        labels[position_ids == 0] = -100

        return {"input_ids": input_ids, "labels": labels, "position_ids": position_ids}


class RecipeDataLoader:
    """
    Batches of micro_batch_size packed rows of a version 3 recipe, for Trainer. Every
    rank reads only its own documents. state_dict is the position after the last batch
    yielded, as Trainer saves it between steps
    """

    def __init__(
        self,
        recipe: Recipe,
        seq_len: int,
        micro_batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        workers: int = 4,
        prefetch_chunks: int = 4,
        pin_memory: bool = False,
    ) -> None:
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be greater than 0")

        self.recipe = recipe
        self.micro_batch_size = micro_batch_size
        self.rank = rank
        self.world_size = world_size
        self.workers = workers
        self.prefetch_chunks = prefetch_chunks
        self.pin_memory = pin_memory
        self.packer = TokenPacker(seq_len)

        # The next chunk to read
        self.phase = 0
        self.chunk = 0
        # This rank's tokens handed to the packer, for logging; they run ahead of the
        # trained tokens by the packer's buffer
        self.tokens_by_source = dict.fromkeys(recipe.sources(), 0)
        self.repeated_tokens = 0
        self.skipped_documents = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe.version,
            "phase": self.phase,
            "chunk": self.chunk,
            # Tensors, not ndarrays, so torch.load can keep weights_only=True
            "buffer": torch.from_numpy(self.packer.buffer.copy()),
            "segments": torch.from_numpy(self.packer.segments.copy()),
            "tokens_by_source": dict(self.tokens_by_source),
            "repeated_tokens": self.repeated_tokens,
            "skipped_documents": self.skipped_documents,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("recipe_version") != self.recipe.version:
            raise ValueError(
                "the checkpoint's data state is not a version 3 recipe's; a run can't "
                "change recipe versions on resume"
            )

        self.phase = state["phase"]
        self.chunk = state["chunk"]
        self.packer.buffer = state["buffer"].numpy()
        self.packer.segments = state["segments"].numpy()
        self.tokens_by_source = dict(state["tokens_by_source"])
        self.repeated_tokens = state["repeated_tokens"]
        self.skipped_documents = state["skipped_documents"]

    def stats(self) -> dict[str, int]:
        return {
            **{
                f"tokens/{source}": tokens
                for source, tokens in self.tokens_by_source.items()
            },
            "repeated_tokens": self.repeated_tokens,
            "skipped_documents": self.skipped_documents,
        }

    def __iter__(self) -> Iterator[Batch]:
        # The rows left over from a resumed state come before any new chunk
        yield from self._drain()

        loader = DataLoader(
            ChunkTokenizer(self.recipe),
            batch_size=None,
            sampler=ChunkSampler(
                self.recipe, self.rank, self.world_size, self.phase, self.chunk
            ),
            collate_fn=keep_as_is,
            num_workers=self.workers,
            prefetch_factor=self.prefetch_chunks if self.workers else None,
            # Workers start after CUDA is up, and fork would copy its state
            multiprocessing_context="forkserver" if self.workers else None,
            worker_init_fn=_worker_init if self.workers else None,
            in_order=True,
        )
        cursors = [cursor for phase in self.recipe.phases for cursor in phase.cursors]
        phase_offsets = numpy.cumsum([0] + [len(p.cursors) for p in self.recipe.phases])

        for chunk in loader:
            self.packer.add(chunk.tokens, chunk.lengths)
            # Per cursor, then per source: a source may have several cursors
            per_cursor = numpy.bincount(
                chunk.cursors,
                weights=chunk.lengths,
                minlength=len(self.recipe.phases[chunk.phase].cursors),
            )

            for index, tokens in enumerate(per_cursor.tolist()):
                cursor = cursors[int(phase_offsets[chunk.phase]) + index]
                self.tokens_by_source[cursor.source] += int(tokens)

                if cursor.repeat:
                    self.repeated_tokens += int(tokens)

            self.skipped_documents += chunk.skipped
            # The position after this chunk, before any batch from it is yielded
            self.phase, self.chunk = chunk.phase, chunk.chunk + 1

            yield from self._drain()

    def _drain(self) -> Iterator[Batch]:
        while self.packer.rows_available() >= self.micro_batch_size:
            batch = self.packer.take(self.micro_batch_size)

            if self.pin_memory:
                # So the trainer's non_blocking copies really overlap
                batch = {key: value.pin_memory() for key, value in batch.items()}  # type: ignore[assignment]

            yield batch
