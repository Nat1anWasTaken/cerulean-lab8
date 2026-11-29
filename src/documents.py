"""
Documents of a Lance dataset as training reads them: text taken by row address, then
encoded as [BOS, tokens, EOS] int32 arrays, the tokens prepare.py stored in its shards.
"""

import os

import numpy
from lance import LanceDataset
from transformers import PreTrainedTokenizerFast

from .data import TokenArray


def limit_lance_threads(threads: int) -> None:
    """
    Caps the threads Lance starts in this process. By default its tokio runtime
    (TOKIO_WORKER_THREADS) has one thread per CPU, and its IO scheduler
    (LANCE_IO_THREADS) adds more for every dataset and file it reads: ~100 per process
    on a 96-CPU node, and 40 more in a DataLoader worker that reads a recipe's 19
    datasets. Both pools' threads are named lance_background_thread. 8 ranks and their
    workers would exceed the 2048 processes per user (ulimit -u, which counts threads)
    the nodes allow. The pools start the first time the process opens a dataset, so
    this only works before that. A value already in the environment wins
    """
    for name in ("TOKIO_WORKER_THREADS", "LANCE_IO_THREADS"):
        os.environ.setdefault(name, str(threads))


def take_texts(
    dataset: LanceDataset, addresses: numpy.ndarray, column: str
) -> list[str | None]:
    """
    The column's value of every row address, in the order given.

    _take_rows is the one take that addresses rows by _rowaddr (fragment_id << 32 |
    physical offset). take() and LanceFragment.take() count rows after deletions, which
    only agree with the physical offsets while no row of the fragment is deleted. It
    is private, so this is its only caller
    """
    table = dataset._take_rows(
        addresses.astype(numpy.uint64).tolist(), columns=[column]
    )
    texts = table.column(column).to_pylist()

    if len(texts) != addresses.size:
        raise ValueError(f"took {len(texts)} rows of {addresses.size} row addresses")

    return texts


def encode_documents(
    tokenizer: PreTrainedTokenizerFast, texts: list[str]
) -> list[TokenArray]:
    """
    Each text on its own as [BOS, tokens, EOS]. add_special_tokens=False because the
    Llama 3 tokenizer would add BOS itself but no EOS
    """
    encoded = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id

    documents = []
    for token_ids in encoded["input_ids"]:
        document = numpy.empty(len(token_ids) + 2, dtype=numpy.int32)
        document[0] = bos
        document[1:-1] = token_ids
        document[-1] = eos
        documents.append(document)

    return documents
