#!/usr/bin/env bash
# Convert the meta/ columns of version 1/2 shard stores into per-fragment metadata
# columns of their Lance datasets (see src/recipe/convert_meta.py). All arguments
# go to src.recipe.convert_meta:
#
#   mkdir -p logs
#   sbatch scripts/convert-meta.sbatch \
#       --store s3://mix-and-match/sources/dolma-v1_7-wiki-llama3 \
#       --store s3://mix-and-match/sources/dolma-v1_7-wiki-llama3-150b
#
# Needs no GPU, but the H200 partitions require one and allow 12 CPUs per GPU
#SBATCH --job-name=convert-meta
#SBATCH --account=ACD115198
# No partition here: pass --partition or set SBATCH_PARTITION when submitting
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=H200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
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

echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), args: $*"

srun uv run --frozen python -u -m src.recipe.convert_meta "$@"
