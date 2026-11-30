#!/usr/bin/env bash
# Submits one proxy training job per RegMix mixture, after regmix-compile.sbatch has
# compiled and cached their recipes. Runs on the login node: it only calls sbatch.
#
#   scripts/regmix-submit.sh 150M regmix/mixtures-a [SEED] [NAME ...] [-- TRAIN_ARGS ...]
#
# SCALE is the model size; only 150M (step 1's calibrated proxy) is set up. TOKENS (environment, default 1b) picks the setup:
#
#   1b   the proxies: 1,000,341,504 tokens (954 steps of 1,048,576) on 1 GPU, warmup
#        100, Paloma val every 239 steps (about every 0.25B tokens, plus the last step),
#        only the final checkpoint
#   30b  stage 1's reference runs: 30,001,856,512 tokens on 8 GPUs with step 1's
#        settings (train.py defaults: 4,194,304 per step, warmup 1000, evals every 10%)
#
# The recipe is regmix-compile.sbatch's <mixture>-<TOKENS>[-seed<SEED>]. With no NAMEs every mixture in the directory is
# submitted. Arguments after -- go to train.py, e.g. a learning-rate sweep:
#
#   scripts/regmix-submit.sh 150M regmix/mixtures-a 42 olmo -- --muon-lr 0.04 --adamw-lr 6e-3
#
# (then also set VARIANT=lr2x so the run names differ). Run names:
# regmix-<scale>-<TOKENS>-<mixture>[-seed<SEED>][-<VARIANT>]. A run that already has a log is
# skipped, so run names are never reused; resubmit a failed run by hand with
# --resume.
#
# Set DRY_RUN=1 to print the sbatch lines without submitting.

set -euo pipefail

SCALE=${1:?usage: regmix-submit.sh SCALE MIXTURE_DIR [SEED] [NAME ...] [-- ARGS]}
MIXTURES=${2:?usage: regmix-submit.sh SCALE MIXTURE_DIR [SEED] [NAME ...] [-- ARGS]}
shift 2
SEED=42

if [[ $# -gt 0 && $1 != -- ]]; then
    SEED=$1
    shift
fi

names=()

while [[ $# -gt 0 && $1 != -- ]]; do
    names+=("$1")
    shift
done

[[ $# -gt 0 ]] && shift
extra=("$@")

case $SCALE in
    150M) micro=8 ;;
    *) echo "SCALE must be 150M" >&2; exit 1 ;;
esac

TOKENS=${TOKENS:-1b}

case $TOKENS in
    1b)
        resources=(--time=01:30:00)
        setup=(--total-tokens 1000341504 --global-batch-tokens 1048576
            --warmup-steps 100 --decay-fraction 0.2 --eval-every-steps 239
            --ckpt-every-steps 1000)
        ;;
    30b)
        resources=(--gpus-per-node=H200:8 --cpus-per-task=96 --mem=1000G
            --time=04:45:00)
        setup=(--total-tokens 30001856512)
        ;;
    *) echo "TOKENS must be 1b or 30b" >&2; exit 1 ;;
esac

SET=$(basename "$MIXTURES")
SEED_SUFFIX=$([[ $SEED == 42 ]] && echo "" || echo "-seed$SEED")
VARIANT=${VARIANT:+-$VARIANT}
CACHE=${CACHE:-/work/u9216411/acd115198/recipe-cache}

if [[ ${#names[@]} -eq 0 ]]; then
    mapfile -t names < <(find "$MIXTURES" -maxdepth 1 -name '*.json' \
        ! -name sampling.json -printf '%f\n' | sed 's/\.json$//' | sort)
fi

mkdir -p logs

# Runs already in Slurm: a pending job has no log yet
queued=$(squeue -a -u "$USER" -h -o %j)

for name in "${names[@]}"; do
    run=regmix-${SCALE,,}-$TOKENS-$name$SEED_SUFFIX$VARIANT
    recipe=recipes/regmix/$SET/$name-$TOKENS$SEED_SUFFIX

    # -<job>.out from sbatch, -hq<job>.<attempt>.out from the HyperQueue runs of
    # 2026-11-30 (mixtures-a), so those names are never reused either
    if compgen -G "logs/$run-[0-9]*.out" > /dev/null ||
        compgen -G "logs/$run-hq[0-9]*.out" > /dev/null; then
        echo "skip $run: it already has a log"
        continue
    fi

    if grep -qxF "$run" <<<"$queued"; then
        echo "skip $run: already in Slurm"
        continue
    fi

    if [[ ! -f $CACHE/mix-and-match/$recipe/recipe.json ]]; then
        echo "skip $run: $recipe is not cached yet" >&2
        continue
    fi

    command=(sbatch --job-name="$run" "${resources[@]}"
        --exclude='25a-hgpn[123,141,173-177]'
        scripts/train.sbatch
        --recipe "s3://mix-and-match/$recipe" --recipe-cache "$CACHE"
        --model-size "$SCALE" --micro-batch-size "$micro"
        "${setup[@]}" --eval paloma@val
        --output-dir /work/u9216411/acd115198/checkpoints-regmix
        --seed "$SEED" --run-name "$run" "${extra[@]}")

    if [[ ${DRY_RUN:-0} == 1 ]]; then
        echo "${command[*]}"
    else
        "${command[@]}"
    fi
done
