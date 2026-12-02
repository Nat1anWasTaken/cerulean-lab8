#!/usr/bin/env bash
# Import a run's checkpoint into Flock and score it with flock eval run, on any registered
# suites and tasks (full split, bfloat16), then log the result to the Flock tracker:
#
#   sbatch --job-name=eval-<run-name> scripts/eval.sbatch <run-name> <step> <train-commit> \
#       [--suite NAME | --task NAME]...
#
# With no --suite or --task it scores --suite base_easy:qa_rc, Lab 8's eval set (LAB.md).
# NAME is a key of flock.eval.tasks' SUITES or TASKS (flock eval run refuses any other). Chain
# it to a training job so it starts once training succeeds:
#
#   sbatch --dependency=afterok:<train job id> --job-name=eval-dolma-v1_7-150m-30b \
#       scripts/eval.sbatch dolma-v1_7-150m-30b 7153 8c5683d --suite paloma --suite base_easy
#
# <train-commit> is the commit the training log's first line prints. Pass it in rather than
# reading HEAD here, since the checkout may have moved on by the time this job starts.
#
# A MoE checkpoint (one with moe_model.safetensors) is scored by src/eval_checkpoint.py instead
# of being imported, and must be scored from a checkout whose src/ matches <train-commit>.
#
# A dense checkpoint becomes a version of cerulean-labs/<run-name> tagged
# <run-name>-step<step>-<commit>, which names the run, step and code it came from, so the tag
# stays unique across every model we push. Results go to
# checkpoints/<run-name>/eval-step<step>-<names>/, <names> the suites and tasks joined by +.
# They are logged to the Flock tracker (src/loggers.py's WANDB_PROJECT) as an eval run of their
# own, with every task's metrics, each suite's score as suites/<suite>, the hashes, results.json
# and the predictions. Pin that run on the organization's leaderboard to compare it with other
# models; the training run's summary is left alone.
#
# bfloat16 is the scoring dtype the leaderboard ranks by when most eval runs share it: it ranks
# eval runs only under the settings (dtype, attention, batch tokens) most of them were scored
# with, and lists the others unranked.
#
# flock eval run wants a new or empty --out, so a rerun needs that directory moved away first
#SBATCH --job-name=eval
#SBATCH --account=ACD115198
#SBATCH --partition=<h200-partition>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=H200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

usage="usage: sbatch scripts/eval.sbatch <run-name> <step> <train-commit> [--suite NAME | --task NAME]... [--eval-routing predictor|expert_choice]"
if [ $# -lt 3 ]; then
    echo "$usage" >&2
    exit 2
fi

run=$1
step=$2
commit=$3
shift 3

# The --suite and --task arguments for flock eval run, and their names for the output folder
selection=()
names=()
routing=()
while [ $# -gt 0 ]; do
    case "$1" in
        --suite | --task)
            if [ $# -lt 2 ]; then
                echo "$1 needs a NAME; $usage" >&2
                exit 2
            fi
            selection+=("$1" "$2")
            names+=("$2")
            shift 2
            ;;
        --eval-routing)
            # C1's expert_choice router: predictor (default) or expert_choice
            if [ $# -lt 2 ]; then
                echo "$1 needs a NAME; $usage" >&2
                exit 2
            fi
            routing=(--eval-routing "$2")
            names+=("routing-$2")
            shift 2
            ;;
        *)
            echo "unknown argument $1; $usage" >&2
            exit 2
            ;;
    esac
done
if [ ${#selection[@]} -eq 0 ]; then
    selection=(--suite base_easy:qa_rc)
    names=(base_easy:qa_rc "${names[@]}")
fi

tag=$run-step$step-$commit
checkpoint=checkpoints/$run/step-$step
model=cerulean-labs/$run
out=checkpoints/$run/eval-step$step-$(IFS=+; echo "${names[*]}")

echo "job $SLURM_JOB_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES"
echo "checkpoint $checkpoint -> flock:$model@$tag"
test -f "$checkpoint/config.json"

# A checkpoint also holds resume.pt and trainer_state.json for resuming the run. Import only
# the HF files (config, safetensors, tokenizer), hard-linked so nothing is copied
# One staging folder per job: two evals of a checkpoint (e.g. C1's predictor and
# expert_choice routing) may start together, and each one clears its folder first
stage=checkpoints/$run/flock-import-step$step-job$SLURM_JOB_ID
rm -rf "$stage"
mkdir -p "$stage"
for file in "$checkpoint"/*; do
    case "$(basename "$file")" in
        resume.pt | trainer_state.json) ;;
        *) ln "$file" "$stage/" ;;
    esac
done
ls -la "$stage"

if [ -f "$stage/moe_model.safetensors" ]; then
    # A MoE checkpoint: no stock transformers class runs our routers, so flock eval run
    # can't load it. src/eval_checkpoint.py runs flock's evaluate() on our own model
    # instead (same tasks, scoring and results.json), named local:<digest of $stage>.
    # It runs this checkout's code, so src/ must be what trained the checkpoint
    # src/tokenizer.py is left out: 8d2209c (cherry-picked onto every Lab 8 branch) only
    # changes where the same tokenizer files load from, not the model or the tokens
    if ! git diff --quiet "$commit" -- src ':!src/tokenizer.py'; then
        echo "error: src/ differs from $commit, which trained this checkpoint; score it" \
            "from a checkout of $commit (git worktree add <dir> $commit)" >&2
        exit 1
    fi
    uv run --frozen python -m src.eval_checkpoint "$stage" \
        "${selection[@]}" \
        ${routing[@]+"${routing[@]}"} \
        --dtype bfloat16 \
        --out "$out"
else
    # flock from the project environment (uv.lock), the same flock.eval the training eval
    # uses. A second eval of one checkpoint reuses the version its tag names rather than
    # importing the weights again. Read whole before grep: under pipefail, grep -q closing
    # the pipe early could fail the listing and import again. A model not imported yet
    # lists nothing
    versions=$(uv run --frozen flock models versions "$model" 2>/dev/null || true)
    if grep -qF -- "$tag" <<<"$versions"; then
        echo "flock:$model@$tag is already imported"
    else
        uv run --frozen flock models import "$stage" "$model" --tag "$tag"
    fi
    uv run --frozen flock models versions "$model"

    uv run --frozen flock eval run \
        --model "flock:$model@$tag" \
        "${selection[@]}" \
        --dtype bfloat16 \
        --out "$out"
fi

echo "results in $out/results.json"

# A separate step rather than flock eval run --wandb-project: flock eval log logs to the
# signed-in Flock user's organization whatever the wandb SDK's settings say, and refuses a file
# already logged, so a rerun can't duplicate it. The project is src/loggers.py's WANDB_PROJECT
project=$(uv run --frozen python -c "from src.loggers import WANDB_PROJECT; print(WANDB_PROJECT)")
if ! uv run --frozen flock eval log "$out/results.json" --project "$project"; then
    echo "error: logging $out/results.json to the Flock tracker failed; the results are kept," \
        "retry with: uv run flock eval log $out/results.json --project $project" >&2
    exit 1
fi
