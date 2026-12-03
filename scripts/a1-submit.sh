#!/usr/bin/env bash
# A1 submit helper: one training run on one GB200 node, plus its standalone eval chained
# with afterok. usage: scripts/a1-submit.sh <run-name> <total-tokens> <top_p> <final-step> <time> [train.py args...]
set -euo pipefail
run=$1 tokens=$2 p=$3 final=$4 time=$5
shift 5
export PATH=/work/u9216411/acd115198/tools/uv-aarch64:$PATH
export UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64
commit=$(git rev-parse --short HEAD)
train=$(sbatch --parsable --job-name="$run" --account=ACD115198 --partition=gb200_72gpu \
    --gpus-per-node=GB200:4 --cpus-per-task=128 --mem=800G --time="$time" \
    scripts/train.sbatch @configs/stage1-s.args --total-tokens "$tokens" \
    --output-dir /work/u9216411/acd115198/lab8-stage1/a1/checkpoints \
    --router top_p --router-options "{\"top_p\": $p}" --run-name "$run" "$@")
eval=$(sbatch --parsable --dependency=afterok:"$train" --job-name="eval-$run" \
    --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:1 \
    --cpus-per-task=32 --mem=200G --time=01:30:00 \
    scripts/eval.sbatch "$run" "$final" "$commit" --suite base_easy:qa_rc --suite base_easy:qa_bpb)
echo "$run train=$train eval=$eval commit=$commit"
