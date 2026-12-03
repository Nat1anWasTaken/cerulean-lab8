#!/usr/bin/env bash
# Held-out LM loss of one checkpoint (src/eval_heldout.py) on every GPU of one node. All
# arguments go to src.eval_heldout:
#
#   mkdir -p logs
#   PATH=/work/u9216411/acd115198/tools/uv-aarch64:$PATH sbatch \
#       --partition=<gb200-partition> --job-name=heldout-<run-name> \
#       scripts/heldout.sbatch checkpoints/<run-name>/step-<N> \
#       --recipe-cache /work/u9216411/acd115198/recipe-cache
#
# The default is one GB200 node's 4 GPUs. On H200, pass --gpus-per-node=H200:8 (or fewer)
# and an H200 partition, without the aarch64 uv. It writes
# checkpoints/<run-name>/heldout-step<N>-<recipe>.json and logs the metrics to the Flock
# tracker as <run-name>-heldout-step<N>. Scoring takes seconds to a minute; most of the
# job is starting up and reading the ~40M-token set, so cache the held-out recipe first
# (python -m src.recipe.cache --recipe <it>, as for a training recipe)
#SBATCH --job-name=heldout
#SBATCH --account=ACD115198
# No partition here: pass --partition or set SBATCH_PARTITION when submitting
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module purge
module load cuda/13.0

export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-online}"

# Same S3 and aarch64 setup as train.sbatch
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE=flock
export AWS_ENDPOINT_URL=https://s3.flock.cerulean.works
if [[ "$(uname -m)" == aarch64 ]]; then
    export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv-aarch64}"
    export AWS_CONFIG_FILE="$(mktemp -p "$PWD/logs" aws-config-aarch64.XXXXXX)"
    trap 'rm -f "$AWS_CONFIG_FILE"' EXIT
    sed "s|^credential_process = [^ ]*flock |credential_process = $UV_PROJECT_ENVIRONMENT/bin/flock |" \
        "$HOME/.aws/config" >"$AWS_CONFIG_FILE"
fi

echo "job $SLURM_JOB_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, commit $(git rev-parse --short HEAD)"
echo "args: $*"

# --standalone keeps every rank on this node, so loopback is enough (see train.sbatch)
export NCCL_SOCKET_IFNAME=lo
srun uv run --frozen torchrun --standalone --nproc_per_node="$SLURM_GPUS_ON_NODE" \
    -m src.eval_heldout "$@"
