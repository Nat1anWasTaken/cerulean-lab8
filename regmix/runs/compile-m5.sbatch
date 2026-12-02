#!/usr/bin/env bash
# regmix-compile.sbatch with --margin 0.05 and suffix -<TOKENS>-m5:
#   TOKENS=1b|30b sbatch compile-m5.sbatch NAME ...
#SBATCH --account=ACD115198
# No partition here: pass --partition or set SBATCH_PARTITION when submitting
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --exclude=25a-hgpn[123,141,173-177]
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset VIRTUAL_ENV AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE=flock AWS_ENDPOINT_URL=https://s3.flock.cerulean.works
case $TOKENS in 1b) TOTAL=1000341504 ;; 30b) TOTAL=30001856512 ;; 100b) TOTAL=100000071680 ;; esac
CACHE=/work/u9216411/acd115198/recipe-cache
PREFIX=s3://mix-and-match/recipes/regmix/fit-a
uv run --frozen python -m src.regmix.compile --mixtures regmix/fit-a \
    --output-prefix "$PREFIX" --suffix "-$TOKENS-m5" --seed 42 --margin 0.05 \
    --total-tokens "$TOTAL" --meta-cache /work/u9216411/acd115198/recipe-cache --dataset-cache /work/u9216411/acd115198/recipe-cache --names "$@"
for name in "$@"; do
    uv run --frozen python -m src.recipe.cache --recipe "$PREFIX/$name-$TOKENS-m5" --cache "$CACHE"
done
