#!/usr/bin/env bash
# Data loader throughput on one node, without a model (see src/bench_loader.py). All
# arguments go to src.bench_loader:
#
#   mkdir -p logs
#   sbatch scripts/bench-loader.sbatch --recipe s3://mix-and-match/recipes/dolma-v1_7-30b-v3 \
#       --recipe-cache /work/u9216411/acd115198/recipe-cache --world-size 64
#
# It takes a whole 8-GPU node's CPUs (96, 12 per GPU) though it uses no GPU, so each
# of the 8 simulated ranks gets the 12 CPUs it would have in training
#SBATCH --job-name=bench-loader
#SBATCH --account=ACD115198
# No partition here: pass --partition or set SBATCH_PARTITION when submitting
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=H200:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=1000G
#SBATCH --time=00:30:00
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

srun uv run --frozen python -u -m src.bench_loader "$@"
