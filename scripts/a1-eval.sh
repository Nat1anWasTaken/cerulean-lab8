#!/usr/bin/env bash
# Standalone eval of an A1 run's final checkpoint on GB200, chained to its training job.
# usage: scripts/a1-eval.sh <run-name> <final-step> <train-commit> <train-job-id>
set -euo pipefail
export PATH=/work/u9216411/acd115198/tools/uv-aarch64:$PATH
export UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64
sbatch --parsable ${4:+--dependency=afterok:$4} --job-name="eval-$1" \
    --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
    --cpus-per-task=32 --mem=200G --time=01:30:00 \
    scripts/eval.sbatch "$1" "$2" "$3" --suite base_easy:qa_rc --suite base_easy:qa_bpb
