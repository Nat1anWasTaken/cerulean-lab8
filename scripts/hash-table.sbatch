#!/usr/bin/env bash
# Build F1's token-id hash table (src/hash_table.py) on a GB200 node. Arguments go to
# src.hash_table. Submit with an aarch64 uv first on PATH:
#
#   PATH=/work/u9216411/acd115198/tools/uv-aarch64:$PATH sbatch scripts/hash-table.sbatch \
#       --recipe s3://mix-and-match/recipes/regmix/fit-a/fit-code5-30b-m5 \
#       --recipe-cache /work/u9216411/acd115198/recipe-cache \
#       --out /work/u9216411/acd115198/lab8-stage1/f1/hash-table-e32-k4.pt
#SBATCH --job-name=hash-table
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=GB200:1
#SBATCH --cpus-per-task=40
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# Every loader worker loads the tokenizer; 32 of them asking the Hub at once get
# rate limited (HTTP 429), and the tokenizer is already in the local cache
export HF_HUB_OFFLINE=1
# The same S3 setup as scripts/train.sbatch: the flock profile, pointed at the
# environment's own (aarch64) flock CLI
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE=flock AWS_ENDPOINT_URL=https://s3.flock.cerulean.works
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv-aarch64}"
export AWS_CONFIG_FILE="$(mktemp -p "$PWD/logs" aws-config-aarch64.XXXXXX)"
trap 'rm -f "$AWS_CONFIG_FILE"' EXIT
sed "s|^credential_process = [^ ]*flock |credential_process = $UV_PROJECT_ENVIRONMENT/bin/flock |" \
    "$HOME/.aws/config" >"$AWS_CONFIG_FILE"

echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD)"
srun uv run --frozen python -m src.hash_table "$@"
