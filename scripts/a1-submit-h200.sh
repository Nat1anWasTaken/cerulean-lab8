#!/usr/bin/env bash
# A1 on H200: one training run on one 8-GPU node (micro batch 16: 8 x 16 x 4096 = 524,288,
# the same global batch as 4 GB200 x 32), plus its standalone eval chained with afterok.
# usage: scripts/a1-submit-h200.sh <run-name> <final-step> <time> [sbatch-flags --] train.py args...
set -euo pipefail
run=$1 final=$2 time=$3
shift 3
extra=()
while [ $# -gt 0 ] && [ "$1" != -- ] && [[ "$1" == --hold || "$1" == --dependency=* ]]; do extra+=("$1"); shift; done
[ "${1:-}" = -- ] && shift
unset UV_PROJECT_ENVIRONMENT
commit=$(git rev-parse --short HEAD)
train=$(sbatch --parsable "${extra[@]}" --job-name="$run" --account=ACD115198 --partition=h200_256gpu --exclude=25a-hgpn[007,008,123,141,162,168,173-177] \
    --gpus-per-node=H200:8 --cpus-per-task=96 --mem=1000G --time="$time" \
    scripts/train.sbatch @configs/stage1-s.args --micro-batch-size 16 \
    --output-dir /work/u9216411/acd115198/lab8-stage1/a1/checkpoints --router top_p \
    --run-name "$run" "$@")
eval=$(sbatch --parsable --dependency=afterok:"$train" --job-name="eval-$run" \
    --account=ACD115198 --partition=h200_256gpu --exclude=25a-hgpn[007,008,123,141,162,168,173-177] --gpus-per-node=H200:1 \
    --cpus-per-task=12 --mem=100G --time=01:30:00 \
    scripts/eval.sbatch "$run" "$final" "${EVAL_COMMIT:-$commit}" --suite base_easy:qa_rc --suite base_easy:qa_bpb)
echo "$run train=$train eval=$eval commit=$commit"
