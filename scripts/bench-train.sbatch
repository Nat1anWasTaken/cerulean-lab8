#!/usr/bin/env bash
# Training throughput and MFU on synthetic data, without a recipe or eval (see
# src/bench_train.py). All arguments go to src.bench_train:
#
#   mkdir -p logs
#   PATH=/work/u9216411/acd115198/tools/uv-aarch64:$PATH sbatch \
#       --job-name=bench-train-1b scripts/bench-train.sbatch --model-size 1B \
#       --micro-batch-size 16 --run-name debug-bench-train-1b-4gpu
#
# One GB200 node (4 GPUs) by default; uv must be an aarch64 build there, first on PATH
# when submitting, as for scripts/train.sbatch. For fewer GPUs pass e.g.
# --gpus-per-node=GB200:1 on the sbatch line. For several nodes use
# scripts/train.sbatch's multi-node launch with this module instead of train.py
#SBATCH --job-name=bench-train
#SBATCH --account=ACD115198
# No partition here: pass --partition or set SBATCH_PARTITION when submitting
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=GB200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONUNBUFFERED=1
# Like train.sbatch: GB200's aarch64 nodes need an environment of their own
if [[ "$(uname -m)" == aarch64 ]]; then
    export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv-aarch64}"
fi

echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), args: $*"
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv,noheader

# See train.sbatch: loopback for NCCL's bootstrap within one node
export NCCL_SOCKET_IFNAME=lo
srun uv run --frozen torchrun --standalone --nproc_per_node="$SLURM_GPUS_ON_NODE" \
    -m src.bench_train "$@"
