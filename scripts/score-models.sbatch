#!/usr/bin/env bash
# Score one model of the predictive pool on one H200: its Paloma val bits per byte and
# every sampled document's loss (src/recipe/predictive/score_models.py). Arguments go to
# the script:
#
#   sbatch --job-name=score-models-pythia-1b scripts/score-models.sbatch \
#       --sample /work/u9216411/acd115198/predictive/samples/dolma-v1_7-25k \
#       --model EleutherAI/pythia-1b@main \
#       --output /work/u9216411/acd115198/predictive/scores
#
# Models download into $USER's Hugging Face cache on /work, not ~/.cache on /home, which a
# pool of 1-2B models would fill. The token stays the one in ~/.cache/huggingface. Not the
# project root's hub/ and token: those are a teammate's
#SBATCH --job-name=score-models
#SBATCH --account=ACD115198
# No partition here: pass --partition or set SBATCH_PARTITION when submitting
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=H200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=150G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module purge
module load cuda/13.0

export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME=/work/u9216411/acd115198/.cache/huggingface
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token

echo "job $SLURM_JOB_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, commit $(git rev-parse --short HEAD)"
echo "args: $*"

srun uv run --frozen python -m src.recipe.predictive.score_models "$@"
