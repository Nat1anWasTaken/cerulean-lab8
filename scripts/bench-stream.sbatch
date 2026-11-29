#!/usr/bin/env bash
# Tokenizer and Lance random-read measurements (see src/bench_stream.py). All
# arguments go to src.bench_stream:
#
#   mkdir -p logs
#   sbatch scripts/bench-stream.sbatch \
#       --store-template 's3://mix-and-match/sources/dolma-v1_7-{source}-llama3' \
#       --take-source cc_en_head
#SBATCH --job-name=bench-stream
#SBATCH --account=ACD115198
#SBATCH --partition=<h200-partition>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=H200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# Same S3 setup as train.sbatch: the flock profile renews its keys, and pyarrow needs the
# endpoint spelled out
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE=flock
export AWS_ENDPOINT_URL=https://s3.flock.cerulean.works

export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), args: $*"
echo "cpus: $(taskset -cp $$)"

srun uv run --frozen python -u -m src.bench_stream "$@"
