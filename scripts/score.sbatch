#!/usr/bin/env bash
# Run a scorer (src/recipe/scorers/) online, reading the dataset from S3 and writing its
# column under the meta root (see src/recipe/scorers/harness.py). The first argument is
# the scorer module, the rest go to it:
#
#   mkdir -p logs
#   sbatch scripts/score.sbatch src.recipe.scorers.text_length \
#       --dataset s3://flock-datasets/dolma-v1_7/wiki/train --fragments all \
#       --run-name score-text_length-dolma-v1_7-wiki
#
# For a large dataset, submit N jobs with --part I/N, then one with --merge-parts N
# (sbatch --dependency=afterok:<the parts>). Needs no GPU, but the H200 partitions
# require one and allow 12 CPUs per GPU
#SBATCH --job-name=score
#SBATCH --account=ACD115198
# No partition here: pass --partition or set SBATCH_PARTITION when submitting
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=H200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# Same S3 setup as train.sbatch: the flock profile renews its keys, and pyarrow needs the
# endpoint spelled out
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE=flock
export AWS_ENDPOINT_URL=https://s3.flock.cerulean.works

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Several of these jobs can share a node, under its limit of 2048 processes per user
# (ulimit -u counts threads). Each scorer worker fetches S3 keys through the flock CLI
# (credential_process), whose numpy would otherwise start an OpenBLAS thread per CPU
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

module=$1
shift
echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), $module $*"

srun uv run --frozen python -u -m "$module" --workers "$SLURM_CPUS_PER_TASK" "$@"
