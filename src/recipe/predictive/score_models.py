"""
Score one model of the pool: its Paloma val bits per byte, and the loss of every document
of a sample from sample.py. labels.py ranks the models by the first and each document's
losses against that ranking.

    uv run python -m src.recipe.predictive.score_models \\
        --sample /work/.../predictive/samples/dolma-v1_7-25k \\
        --model EleutherAI/pythia-1b@main --output /work/.../predictive/scores

Both are scored the way flock scores Paloma, with flock's own code, so they are the same
measurement: ScoringModel.rolling_loglikelihood over disjoint windows of --window tokens
(2048, Paloma's), one BOS-or-EOS prefix token, natural-log sums in FP64, divided by
UTF-8 bytes. Paloma val is the paloma@val eval of train.py (the test split's tasks on
their val split), so the test split is never looked at.

Output, under <output>/<slug>/ (slug: the repo with / as __, and the commit):

    model.json          the resolved model (repo@commit) and these arguments
    paloma_val.json     eval/paloma@val/<source>/bits_per_byte and .../macro/...
    <source>.npz        logprob (nats, FP64) and num_tokens per sampled document, in the
                        sample's row order; bits per byte = -logprob / ln 2 / cut_bytes

Every file is written whole under a temporary name, and an existing one is skipped, so a
rerun resumes.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy
import pyarrow.parquet as pq
import torch
from flock.eval.model import ModelRef, ScoringModel, load_tokenizer
from flock.eval.run import prepare_task, score_prepared
from transformers import AutoModelForCausalLM

from ...evaluation import parse_eval_spec, spec_metrics
from ..compile import compiler_record

PALOMA_VAL = "paloma@val"
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def load_model(arguments: argparse.Namespace) -> ScoringModel:
    """
    ScoringModel.from_pretrained, except with --max-length: a config without
    max_position_embeddings (Falcon's ALiBi models) needs the length given
    """
    dtype = DTYPES[arguments.dtype]

    if arguments.max_length is None:
        return ScoringModel.from_pretrained(
            arguments.model,
            dtype=dtype,
            batch_tokens=arguments.batch_tokens,
            add_bos=arguments.add_bos,
        )

    ref = ModelRef.parse(arguments.model).resolve()
    model = AutoModelForCausalLM.from_pretrained(
        ref.repo, revision=ref.revision, dtype=dtype, device_map="cuda"
    )
    return ScoringModel(
        model,
        load_tokenizer(ref),
        name=str(ref),
        max_length=arguments.max_length,
        batch_tokens=arguments.batch_tokens,
        add_bos=arguments.add_bos,
    )


def slug(name: str) -> str:
    """allenai/OLMo-1B-hf@<commit> -> allenai__OLMo-1B-hf@<first 10 of commit>"""
    repo, _, revision = name.partition("@")
    return f"{repo.replace('/', '__')}@{revision[:10]}"


def write_json(path: Path, content: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2))
    temporary.rename(path)


def score_paloma_val(scorer: ScoringModel, path: Path) -> None:
    if path.exists():
        print(f"{path} exists, skipped", flush=True)
        return

    start = time.monotonic()
    spec = parse_eval_spec(PALOMA_VAL)
    by_task = {
        task.name: score_prepared(scorer, prepare_task(scorer, task)).metrics
        for task in spec.tasks
    }
    metrics = spec_metrics(spec, by_task)
    write_json(path, {"metrics": metrics, "seconds": time.monotonic() - start})
    macro = metrics[f"eval/{PALOMA_VAL}/macro/bits_per_byte"]
    print(
        f"{PALOMA_VAL}: macro bits per byte {macro:.4f} "
        f"({metrics[f'eval/{PALOMA_VAL}/macro/members']:.0f} sources) "
        f"in {time.monotonic() - start:.0f} s",
        flush=True,
    )


def score_sample(
    scorer: ScoringModel, sample: Path, output: Path, arguments: argparse.Namespace
) -> None:
    for parquet in sorted(sample.glob("*.parquet")):
        path = output / f"{parquet.stem}.npz"

        if path.exists():
            print(f"{path} exists, skipped", flush=True)
            continue

        table = pq.read_table(parquet, columns=["text", "cut_bytes"])
        texts = table.column("text").to_pylist()
        cut_bytes = table.column("cut_bytes").to_numpy()
        logprob = numpy.empty(len(texts), dtype=numpy.float64)
        num_tokens = numpy.empty(len(texts), dtype=numpy.int64)
        start = time.monotonic()

        for begin in range(0, len(texts), arguments.chunk):
            end = min(begin + arguments.chunk, len(texts))
            scores = scorer.rolling_loglikelihood(texts[begin:end], arguments.window)
            logprob[begin:end] = scores.logprob.cpu().numpy()
            num_tokens[begin:end] = scores.num_tokens.cpu().numpy()

        if not numpy.all(numpy.isfinite(logprob)):
            raise ValueError(f"{parquet.stem}: non-finite log-probabilities")

        seconds = time.monotonic() - start
        bpb = -logprob.sum() / math.log(2) / cut_bytes.sum()
        temporary = path.with_name(path.stem + ".tmp.npz")
        numpy.savez(temporary, logprob=logprob, num_tokens=num_tokens)
        temporary.rename(path)
        print(
            f"{parquet.stem}: {len(texts):,} documents, {int(num_tokens.sum()):,} tokens "
            f"in {seconds:.0f} s ({num_tokens.sum() / seconds:,.0f} tokens/s), "
            f"bits per byte {bpb:.4f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sample", required=True, help="a directory from sample.py")
    parser.add_argument("--model", required=True, help="repo@revision")
    parser.add_argument("--output", required=True, help="root of every model's scores")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bfloat16")
    parser.add_argument("--batch-tokens", type=int, default=32768)
    parser.add_argument("--max-length", type=int, help="for configs without one")
    parser.add_argument("--add-bos", action="store_true", help="for Gemma, as OLMES")
    parser.add_argument("--window", type=int, default=2048, help="Paloma's window")
    parser.add_argument("--chunk", type=int, default=4096, help="texts per call")
    parser.add_argument("--skip-sample", action="store_true", help="Paloma val only")
    arguments = parser.parse_args()

    torch.set_grad_enabled(False)
    scorer = load_model(arguments)
    output = Path(arguments.output) / slug(scorer.name)
    output.mkdir(parents=True, exist_ok=True)
    print(f"{scorer.name} -> {output}, max_length {scorer.max_length}", flush=True)
    write_json(
        output / "model.json",
        {
            "model": scorer.name,
            "record": compiler_record(main, Path(__file__).resolve(), arguments),
            "host": os.uname().nodename,
        },
    )
    score_paloma_val(scorer, output / "paloma_val.json")

    if not arguments.skip_sample:
        score_sample(scorer, Path(arguments.sample), output, arguments)


if __name__ == "__main__":
    sys.exit(main())
