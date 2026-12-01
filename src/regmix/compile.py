"""
Compiles a recipe for every mixture src.regmix.sample wrote, in one process:

    uv run python -m src.regmix.compile --mixtures regmix/mixtures-a \\
        --total-tokens 1000341504 --suffix -1b \\
        --output-prefix s3://mix-and-match/recipes/regmix/mixtures-a

writes <output-prefix>/<name><suffix> for each <name>.json in --mixtures (or only the
--names given). Each recipe selects exactly the documents compilers/dolma_v1_7_weighted.py
selects for that --weights file with the same other arguments: the same compiler code,
budgets and samples (recipe.json only differs in recording all 19 sources' calibration
and this command's argv). The difference is cost. Opening Dolma's 19 sources (reading every scored
fragment's text_length and paloma_decontamination columns, then calibrating tokens
per character) takes most of a compile's ~8 minutes, and here it happens once.

Why the recipes match: dolma_v1_7_weighted's compile starts from a fresh generator
seeded by --seed, and the sources' calibration has its own generator, so opening all 19
sources at once (instead of only the weighted ones) changes no sample. Before each
mixture the generator is reset to --seed and the phases and cursors are cleared.

A recipe that already exists is skipped, so a cut-off job can be resubmitted.
"""

import argparse
import inspect
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy
import pyarrow.fs

from ..recipe.cache import copy_columns
from ..recipe.compile import (
    DEFAULT_TOKENIZER,
    DEFAULT_WORKERS,
    LENGTH_KIND,
    Context,
    compiler_record,
)
from ..recipe.compilers import dolma_v1_7_weighted
from ..recipe.compilers.dolma_v1_7 import PLACEHOLDER, WEIGHTS
from ..recipe.metadata import DEFAULT_ROOT
from ..recipe.recipe import RECIPE_FILE, write_recipe
from ..tokenizer import open_filesystem


def mixture_names(directory: Path) -> list[str]:
    return sorted(
        path.stem for path in directory.glob("*.json") if path.name != "sampling.json"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mixtures", type=Path, required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument(
        "--suffix", default="", help="recipe names are <mixture><suffix>, e.g. -1b"
    )
    parser.add_argument("--names", nargs="*", help="only these mixtures")
    parser.add_argument(
        "--writers", type=int, default=16, help="recipes written to S3 at once"
    )
    # The harness's common arguments, with its defaults (src.recipe.compile.run)
    parser.add_argument("--total-tokens", type=int, required=True)
    parser.add_argument("--margin", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--meta", default=DEFAULT_ROOT)
    parser.add_argument(
        "--dataset-cache",
        help="read the sources' Lance datasets from this cache instead of S3 "
        "(src.recipe.compile)",
    )
    parser.add_argument(
        "--meta-cache",
        help="copy the columns the compile reads from --meta into this cache first "
        "(src.recipe.cache) and read them there, so S3 is only read up front",
    )
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    dolma_v1_7_weighted.add_arguments(parser)
    # add_arguments makes --weights required; here each mixture sets it
    for action in parser._actions:
        if action.dest == "weights":
            action.required = False

    arguments = parser.parse_args()
    names = arguments.names or mixture_names(arguments.mixtures)

    if not names:
        raise ValueError(f"no mixtures in {arguments.mixtures}")

    prefix = arguments.output_prefix.rstrip("/")
    outputs = {name: f"{prefix}/{name}{arguments.suffix}" for name in names}
    # One filesystem for every check: each new S3 filesystem runs the AWS profile's
    # credential process (~5 s), so a ShardStore per recipe took ~20 min for 257
    filesystem, root = open_filesystem(prefix)
    infos = filesystem.get_file_info(
        [f"{root.rstrip('/')}/{name}{arguments.suffix}/{RECIPE_FILE}" for name in names]
    )
    todo = [
        name
        for name, info in zip(names, infos)
        if info.type == pyarrow.fs.FileType.NotFound
    ]
    print(
        f"{len(names) - len(todo)} of {len(names)} recipes exist; compiling {len(todo)}"
    )

    if not todo:
        return

    # Check every mixture before the slow part
    weights = {
        name: dolma_v1_7_weighted.load_weights(arguments.mixtures / f"{name}.json")
        for name in todo
    }

    # The recipe records dolma_v1_7_weighted's code, as its own run() would
    compile_function = dolma_v1_7_weighted.compile
    path = Path(inspect.getsourcefile(compile_function)).resolve()
    compiler_source = path.read_text()

    if arguments.meta_cache is not None:
        started = time.monotonic()
        arguments.meta = copy_columns(
            [arguments.dataset_template.replace(PLACEHOLDER, name) for name in WEIGHTS],
            [LENGTH_KIND, arguments.kind],
            Path(arguments.meta_cache),
            arguments.meta,
        )
        print(f"copied columns in {time.monotonic() - started:.0f} s", flush=True)

    context = Context(arguments)
    started = time.monotonic()
    sources, clean = dolma_v1_7_weighted.open_clean(context, list(WEIGHTS))
    print(
        f"opened {len(sources)} sources in {time.monotonic() - started:.0f} s",
        flush=True,
    )

    # Sampling stays on this thread, in order (see src.recipe.compile on determinism);
    # only the writes, a few hundred small S3 files per recipe at ~1 s each, run on a
    # pool, --writers recipes at a time
    pending: list[Future] = []

    with ThreadPoolExecutor(max_workers=arguments.writers) as pool:
        for index, name in enumerate(todo):
            arguments.weights = str(arguments.mixtures / f"{name}.json")
            context.random_generator = numpy.random.default_rng(arguments.seed)
            context.phases = []
            context.cursors = []
            print(f"[{index + 1}/{len(todo)}] {name} -> {outputs[name]}", flush=True)

            dolma_v1_7_weighted.select(context, sources, clean, weights[name])
            # Recorded as dolma_v1_7_weighted's own arguments for this mixture
            record = compiler_record(compile_function, path, arguments)
            record["arguments"] = {
                key: value
                for key, value in vars(arguments).items()
                if key
                not in ("mixtures", "output_prefix", "suffix", "names", "writers")
            } | {"output": outputs[name]}
            recipe, selections = context.build(record)
            pending.append(
                pool.submit(
                    write_recipe, outputs[name], recipe, selections, compiler_source
                )
            )

            # Report finished writes, and fail early on one that raised
            for future in [f for f in pending if f.done()]:
                pending.remove(future)
                written = future.result()
                print(
                    f"wrote {written.uri}: {written.total_tokens:,} estimated tokens",
                    flush=True,
                )

            # Don't run ahead of the writers (each holds a recipe's selections)
            while len(pending) > 2 * arguments.writers:
                future = next(as_completed(pending))
                pending.remove(future)
                written = future.result()
                print(
                    f"wrote {written.uri}: {written.total_tokens:,} estimated tokens",
                    flush=True,
                )

        for future in as_completed(pending):
            written = future.result()
            print(
                f"wrote {written.uri}: {written.total_tokens:,} estimated tokens",
                flush=True,
            )

    if record["git_dirty"]:
        print(
            "warning: uncommitted changes in the working tree; "
            f"git commit {record['git_commit']} may not reproduce these recipes"
        )


if __name__ == "__main__":
    main()
