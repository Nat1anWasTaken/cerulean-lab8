# cerulean-lab8

Our repo for **Lab 8: Hoops and Loops** (see [`LAB.md`](LAB.md)). The task is to train the best
model we can with **≤ 1B active parameters** and at most 768 H200-hours per run, ranked by the
macro average of three Flock suites: `base_easy:qa_rc`, `basic_skills` and `mmlu`. Every run
logs to Flock's `lab8` project. The experiment plan and results
live in Notion; `LAB.md` links to them.

The training stack is mostly handwritten and comes from Lab 6. Lab 7 added the data side:
Lance-backed recipes, per-document scorers, recipe compilers and RegMix. Lab 8 builds model
architecture experiments (mixture of experts, looped transformers) on top of both.

## Lab 7: Data Curation (previous lab)

Lab 7 asked for a data recipe that gets a 1B Llama 3.2–style model to **≤ 1.00 bits per byte**
on the macro average of Paloma's 9 sources, using as few training tokens as possible. Its runs
are in Flock's `lab7-data-curation` project. The results below are kept as a record and as
the starting point for Lab 8's data.

### Result

The best run is **`regmix-1b-7.5b-fit-code5-branch8586`**: **0.910 BPB** on the Paloma test
split (9-source macro), with `oj_total_tokens` = **7,502,561,280**.

- **Data:** the `fit-code5` mixture of Dolma v1.7's 19 sources
  ([`regmix/fit-a/fit-code5.json`](regmix/fit-a/fit-code5.json)), picked by RegMix (see
  below). Every source is Paloma-decontaminated.
- **Schedule:** `regmix-1b-30b-fit-code5-trunk` is a 1B run with a WSD schedule over a 30B
  horizon. The best run branches off it at step 8586 (4.5B tokens) with `--init-from`, and
  decays to 7.5B tokens.
- **Code:** both runs trained from commit `75f1cc9`, `exp/regmix` before it was rebased
  onto main and merged in #18.

| Mixture | OLMo 7B-v1.7 | fit-code5 |
| --- | ---: | ---: |
| falcon-refinedweb-filtered | 26.6% | 43.0% |
| reddit | 4.7% | 12.6% |
| c4-filtered | 8.1% | 10.1% |
| cc_en_head / middle / tail | 34.8% | 15.3% |
| redpajama-stackexchange | 1.1% | 5.8% |
| tulu_flan | 1.0% | 5.1% |
| starcoder | 15.4% | 5.0% (fixed by hand) |
| other 10 sources | 8.3% | 3.1% |

#### Other runs

The table shows the Paloma 9-source macro BPB of 150M models trained on 30B tokens. Each
run has a Flock page at `https://flock-api.cerulean.works/cerulean-labs/lab7-data-curation/runs/<run name>`.

| Run | Data | BPB | Split |
| --- | --- | ---: | --- |
| `dolma-v1_7-150m-30b` | Dolma v1.7, OLMo's mix | 1.049 | test |
| `pile-uncopyrighted-dedup-150m-30b` | The Pile, deduplicated | 1.089 | test |
| `fasttext-filter-150m-30b-dclm-frac1.0` | Dolma v1.7, DCLM scorer, keep 100% | 1.037 | test |
| `fasttext-filter-150m-30b-dclm-frac0.3` | Dolma v1.7, DCLM scorer, keep the top 30% | 1.051 | test |
| `preselect-150m-30b-frac1.0-r2` | Dolma v1.7, PreSelect scorer, keep 100% | 1.041 | test |
| `preselect-150m-30b-frac0.1-r2` | Dolma v1.7, PreSelect scorer, keep the top 10% | 1.072 | test |
| `preselect-paloma-150m-30b-frac0.7` | Dolma v1.7, our Paloma-targeted PreSelect, keep 70% | 1.046 | test |
| `regmix-150m-30b-olmo-32gpu-m5-r2` | Dolma v1.7, OLMo's mix | 1.036 | val |
| `regmix-150m-30b-fit-code5-32gpu-m5` | Dolma v1.7, fit-code5 | 1.033 | val |

On Paloma, keeping fewer documents by a quality score made the model worse for every
classifier we tried. The filtered mixtures did well on other downstream tasks, so the
code stays in the repo.

## Repository layout

```
train.py                    training entry point (model sizes, DDP, optimizer, schedule, evals)
src/
  model.py                  LlamaCausalLM, HF-compatible (swappable with LlamaForCausalLM)
  optimizer.py              Muon + AdamW, warmup-stable-decay schedule
  loss.py                   fused, chunked lm_head + cross entropy
  trainer.py                training loop with eval, checkpoint and log hooks
  recipe_loader.py          streams a recipe: sampler -> DataLoader workers (tokenize) -> packer
  evaluation.py             in-training Flock evals (e.g. --eval paloma@val)
  recipe/
    recipe.py, compile.py   version 3 recipes and the compiler harness
    compilers/              dolma_v1_7 (OLMo's mix), _weighted (RegMix), _preselect (filtering),
                            _mix (DataDecide-style blends), pile, identity
    scorers/                text_length, paloma_decontamination, text_hash (dedup),
                            preselect, preselect_paloma, dclm, lance_column
    predictive/             our Paloma-targeted PreSelect classifier (sample, score, label)
    cache.py                copies a recipe and its Lance files to /work
  regmix/                   RegMix: sample mixtures, compile them, read results, fit regressors
  datadecide/               converts DataDecide checkpoints and scores them on Paloma
regmix/                     mixtures-a (512 sampled mixtures), fit-a (picked mixtures),
                            analysis/ and runs/ (scripts of the final experiments, kept as a record)
scripts/                    sbatch wrappers for nano4 (train, eval, cache, score) and F1
```

## Data pipeline

```
scorers   Lance dataset ──scan──> per-fragment metadata columns    s3://mix-and-match/meta/...
          (text_length, paloma_decontamination, dclm, ...)          src/recipe/scorers/
compile   columns + estimated token lengths ──rules──> recipe v3   src/recipe/compilers/
cache     recipe + the Lance files it selects ──copy──> /work      src/recipe/cache.py
train     sampler -> DataLoader workers (take, tokenize) -> packer -> Trainer
```

- A version 3 recipe selects documents by Lance row address in a pinned dataset version.
  Nothing is tokenized ahead of time: DataLoader workers take the text and tokenize it
  while training runs.
- Compilers budget tokens from each document's character count times a per-source
  tokens-per-character ratio calibrated at compile time (`src/recipe/lengths.py`).
  `--margin` absorbs the estimation error, and `train.py` stops at `--total-tokens`.
- Paloma decontamination follows Paloma App. C.1
  (`src/recipe/scorers/paloma_decontamination.py`). The compilers only sample documents it
  marks clean.
- Datasets too large to score in one job: split the scorer with `--part I/N` and combine
  the parts with `--merge-parts N`. On Forerunner1, whose compute nodes have no internet,
  use `scripts/submit-f1.sh`.

## RegMix

RegMix follows Liu et al., 2024 (arXiv:2407.01492). Its modules are in `src/regmix/` and
its data is in `regmix/`.

1. `src.regmix.sample` draws 512 Dirichlet mixtures around OLMo's prior, flattened with
   temperature 0.5, and writes them to `regmix/mixtures-a/`.
2. `src.regmix.compile` (`scripts/regmix-compile.sbatch`) compiles all of them in one
   process. `scripts/regmix-submit.sh` then trains one 150M proxy per mixture on 1B tokens.
3. `src.regmix.fit` fits one LightGBM regressor per Paloma source on the proxies' val BPB.
   The predicted macro BPB is the mean of the 9 predictions.
4. `regmix/fit-a/make_fit_a.py` scores 1M sampled mixtures with the regressors and
   averages the 100 with the lowest prediction to get `fit`. `fit-code5` is `fit` with
   starcoder set to 5% by hand.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) with Python 3.14.

```bash
uv sync
```

On Linux, PyPI's torch wheels ship with CUDA. macOS gets CPU wheels for local development.
`fasttext` has no Python 3.14 wheel, so build it once on a compute node. Later syncs
reuse the wheel from the uv cache.

## Usage

Run everything on Slurm compute nodes (`--account=ACD115198`). Every run logs to Flock,
project `lab8`. Run names follow `<experiment>-<scale>-<tokens>[-<variant>]`
(see `AGENTS.md`).

```bash
mkdir -p logs

# 1. score a dataset (repeat per scorer and dataset)
sbatch scripts/score.sbatch src.recipe.scorers.text_length \
    --dataset s3://flock-datasets/dolma-v1_7/wiki/train --fragments all \
    --run-name score-text_length-dolma-v1_7-wiki

# 2. compile a recipe, e.g. Dolma v1.7 at given source weights
uv run python -m src.recipe.compilers.dolma_v1_7_weighted \
    --weights regmix/fit-a/fit-code5.json --total-tokens 30001856512 \
    --output s3://mix-and-match/recipes/regmix/fit-a/fit-code5-30b

# 3. copy it to /work
sbatch scripts/cache-recipe.sbatch --recipe s3://mix-and-match/recipes/regmix/fit-a/fit-code5-30b \
    --cache /work/u9216411/acd115198/recipe-cache

# 4. train (--total-tokens must be a multiple of --global-batch-tokens, 524,288 by default)
sbatch --job-name=<run-name> scripts/train.sbatch \
    --recipe s3://mix-and-match/recipes/regmix/fit-a/fit-code5-30b \
    --recipe-cache /work/u9216411/acd115198/recipe-cache \
    --model-size 1B --total-tokens 30001856512 --eval paloma@val --run-name <run-name>

# 5. score a checkpoint and log it to Flock as an eval run (with no --suite or --task it
#    scores Paloma; LAB.md lists the suites and tasks we score every experiment on)
sbatch --job-name=eval-<run-name> scripts/eval.sbatch <run-name> <step> <train-commit> \
    [--suite NAME | --task NAME]...
```

Each script's header documents its full options. A few `train.py` options Lab 7 relied on:

- `--init-from`: branch a WSD decay off a stable-phase checkpoint.
- `--stop-when`: end a run early once a metric crosses a threshold.
- `--decay-shape`, `--decay-fraction`: the shape and length of the decay.

## Branches

- **In main:** `exp/regmix` (#18) and `exp/fasttext-filter` (#19, which includes
  `exp/preselect` and `exp/preselect-paloma`).
- **Not in main:** the `exp/embedding-ml-transfer*` branches. They are a separate research
  project, built on an older main.
