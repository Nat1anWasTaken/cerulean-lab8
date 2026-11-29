"""
Token lengths of documents that were never tokenized: each document's characters (the
text_length column, src/recipe/scorers/text_length.py) times its source's tokens per
character, plus BOS and EOS. Compilers budget with these estimates; train.py stops at
--total-tokens however many tokens the documents really have, so the recipe's --margin
absorbs the error.

The tokens per character of a source are calibrated at compile time from a sample of
CALIBRATION_DOCUMENTS of its documents, drawn with probability proportional to their
characters (PPS, with replacement), as the mean of each sampled document's own tokens
per character. That is the Hansen-Hurwitz estimator of sum(tokens) / sum(characters):
unbiased, and its error depends only on how much the documents' ratios differ, not on
how heavy-tailed their lengths are. A plain sample's sum(tokens) / sum(characters)
was off by 7% on StarCoder, where a few huge files hold much of the text. A document
longer than WINDOW_CHARACTERS has a random window of that many characters tokenized
for its ratio, so a sample of long documents stays cheap. The draws depend only on
(seed, text_length), so the same compile gives the same recipe.

Error: one ratio per source, so a document's estimate is off by however much its own
ratio differs (code and prose differ a lot), but a cursor's total sums millions of
documents. Measured on dolma-v1_7-30b-lance by tokenizing every document: the recipe's
total within 0.09% of the real tokens, every source within 1.3% (StarCoder 0.34%), so
the default --margin of 1% covers it.
"""

import dataclasses
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy
from lance import LanceDataset
from transformers import PreTrainedTokenizerFast

from ..documents import take_texts

CALIBRATION_DOCUMENTS = 4096
WINDOW_CHARACTERS = 8192
# Threads taking the sampled documents: each take is latency bound on S3
READ_THREADS = 64
# Documents per take
TAKE_DOCUMENTS = 64
# BOS and EOS around every document (src/documents.py encode_documents)
SPECIAL_TOKENS = 2


@dataclass(frozen=True)
class Calibration:
    tokens_per_character: float
    # Of tokens_per_character, from the spread of the sampled documents' ratios
    standard_error: float
    # What it was measured on
    documents: int
    characters: int

    def to_dict(self) -> dict[str, float]:
        return dataclasses.asdict(self)


def calibrate(
    dataset: LanceDataset,
    characters: Mapping[int, numpy.ndarray],
    tokenizer: PreTrainedTokenizerFast,
    seed: int,
    workers: int = READ_THREADS,
) -> Calibration:
    """
    The tokenizer's tokens per character of text (without BOS and EOS), from documents
    drawn in proportion to characters, each fragment's text_length by physical row
    """
    fragment_ids = list(characters)
    lengths = numpy.concatenate([characters[f] for f in fragment_ids]).astype(
        numpy.float64
    )
    starts = numpy.cumsum([0] + [characters[f].size for f in fragment_ids])

    if lengths.sum() <= 0:
        raise ValueError(f"{dataset.uri}: every document is empty")

    random_generator = numpy.random.default_rng([seed, 1])
    drawn = numpy.sort(
        random_generator.choice(
            lengths.size, size=CALIBRATION_DOCUMENTS, p=lengths / lengths.sum()
        )
    )
    fragment_index = numpy.searchsorted(starts, drawn, side="right") - 1
    addresses = (
        numpy.array(fragment_ids, dtype=numpy.uint64)[fragment_index]
        << numpy.uint64(32)
    ) + (drawn - starts[fragment_index]).astype(numpy.uint64)

    def take(start: int) -> list[str | None]:
        return take_texts(dataset, addresses[start : start + TAKE_DOCUMENTS], "text")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        texts = [
            text
            for part in pool.map(take, range(0, addresses.size, TAKE_DOCUMENTS))
            for text in part
        ]

    windows = []

    for text in texts:
        if not text:
            raise ValueError(f"{dataset.uri}: a document with text_length > 0 is empty")

        if len(text) > WINDOW_CHARACTERS:
            start = int(random_generator.integers(len(text) - WINDOW_CHARACTERS + 1))
            text = text[start : start + WINDOW_CHARACTERS]

        windows.append(text)

    encoded = tokenizer(windows, add_special_tokens=False, return_attention_mask=False)
    ratios = numpy.array(
        [
            len(token_ids) / len(window)
            for token_ids, window in zip(encoded["input_ids"], windows, strict=True)
        ]
    )
    return Calibration(
        tokens_per_character=float(ratios.mean()),
        standard_error=float(ratios.std(ddof=1) / numpy.sqrt(ratios.size)),
        documents=int(ratios.size),
        characters=sum(len(window) for window in windows),
    )


def estimate_tokens(
    characters: numpy.ndarray, tokens_per_character: float
) -> numpy.ndarray:
    """
    Each document's estimated tokens as training reads it ([BOS, text, EOS]); 0 for a
    row with no text, which is not a document
    """
    characters = numpy.asarray(characters, dtype=numpy.int64)
    tokens = numpy.rint(characters * tokens_per_character).astype(numpy.int64)
    return numpy.where(characters > 0, tokens + SPECIAL_TOKENS, 0)
