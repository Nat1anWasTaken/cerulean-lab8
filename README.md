# scaling-llama-3-2

A mostly handwritten training stack for Llama 3.2–style language models. We use it for **Lab 6: Predictable Scaling**. The goal is to develop a training recipe through small-scale experiments, check that it transfers to larger runs, and then train a **1B model from scratch on 200B tokens of FineWeb-Edu**. The target is the lowest possible perplexity, along with an accurate forecast of that perplexity.

The stack is meant to outlive this lab. Both members of the pair should be able to explain every component: model, optimizer, data loading, packing, loss and checkpointing.

---

## Architecture

The stack uses the same interfaces as HuggingFace Transformers. This lets us swap HF's `LlamaForCausalLM` in for our own model, or test any single component against an HF reference, without implementing everything first.

```mermaid
flowchart TB
    EC["ExperimentConfig"] --> MC["ModelConfig / LlamaConfig"]
    EC --> TC["TrainingConfig"]

    MC --> LM["LlamaCausalLM"]
    LM --> DB["DecoderBlock × L"]
    DB --> AT["GQAttention + RoPE"]
    DB --> FF["RMSNorm + SwiGLU"]

    LM -.-> MI["CausalLM Interface"]
    HF["HF LlamaForCausalLM"] -.-> MI

    RC["Compiled recipe (v3)"] --> SM["ChunkSampler"]
    SM --> DL["torch DataLoader workers<br/>Lance take + tokenize"]
    DL --> PK["TokenPacker"]
    PK --> TR["Trainer"]

    TC --> TR
    MI --> TR

    TR --> LF["LossComputer"]
    TR --> OP["Optimizer"]
    TR --> LR["LRScheduler"]
    TR --> EV["Evaluator"]
    TR --> CP["CheckpointManager"]
    TR --> LG["WandbLogger"]

    classDef trainer fill:#2563eb,stroke:#1d4ed8,stroke-width:4px,color:#ffffff,font-weight:bold
    class TR trainer
```

## Data pipeline

```
scorers   Lance dataset ──scan──> per-fragment metadata columns    s3://mix-and-match/meta/<dataset>/<kind>/<fragment>.npy
          (text_length, paloma_decontamination, ...)               src/recipe/scorers/, src/recipe/metadata.py
compile   columns + estimated token lengths ──rules──> recipe v3   src/recipe/compile.py, src/recipe/compilers/
cache     recipe + the Lance files it selects ──copy──> /work      src/recipe/cache.py
train     RecipeDataLoader: sampler -> workers (take, tokenize) -> packer -> Trainer     src/recipe_loader.py
```

- A version 3 recipe (`src/recipe/recipe.py`) selects documents by Lance row address (fragment id + physical row) of a pinned dataset version. Nothing is tokenized ahead of training: DataLoader workers take the text and tokenize it on the fly.
- Every source needs a `text_length` column. A row is a document if its text is non-empty, and its tokens are estimated from its characters with a per-source tokens/char calibrated at compile time (`src/recipe/lengths.py`), so compiled recipes have `tokens_estimated: true`.
- Training reads from a local copy made by `scripts/cache-recipe.sbatch` (`train.py --recipe-cache`), since random reads from Flock S3 are too slow for training.
- Recipes and metadata columns from the old `prepare.py` shard stores were converted with `src/recipe/convert.py` (recipes, exact lengths, `<recipe>-v3`) and `src/recipe/convert_meta.py` (`meta/` columns).

## Setup

The project uses [uv](https://docs.astral.sh/uv/) with Python 3.14.

```bash
uv sync
```

`pyproject.toml` currently pulls PyTorch from the **CPU** wheel index, for local development. Training nodes need a CUDA build of PyTorch and FlashAttention-3.

## Training

```bash
uv run train.py  # entry point, not implemented yet
```
