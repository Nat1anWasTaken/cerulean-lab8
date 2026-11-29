#!/usr/bin/env bash
# Queues one proxy training run per RegMix mixture on HyperQueue
# (scripts/hq-submit-train.sh), after regmix-compile.sbatch has compiled and cached
# their recipes. Runs on the login node: it only calls hq submit.
#
#   scripts/regmix-submit.sh 150M regmix/mixtures-a [SEED] [NAME ...] [-- TRAIN_ARGS ...]
#
# SCALE is the model size; only 150M (step 1's calibrated proxy) is set up. TOKENS
# (environment, default 1b) picks the setup:
#
#   1b   the proxies: 1,000,341,504 tokens (954 steps of 1,048,576) on 1 GPU, warmup
#        100, Paloma val every 239 steps (about every 0.25B tokens, plus the last step),
#        only the final checkpoint
#   30b  150M/30B runs on 8 GPUs with step 1's settings (train.py defaults: 4,194,304
#        per step, warmup 1000, evals every 10%)
#
# The recipe is regmix-compile.sbatch's <mixture>-<TOKENS>[-seed<SEED>]. With no NAMEs
# every mixture in the directory is queued. Arguments after -- go to train.py, e.g. a
# learning-rate sweep:
#
#   VARIANT=lr2x scripts/regmix-submit.sh 150M regmix/mixtures-a 42 olmo -- --muon-lr 0.04
#
# Run names: regmix-<scale>-<TOKENS>-<mixture>[-seed<SEED>][-<VARIANT>]. A run that
# already has a log is skipped, so run names are never reused. HQ restarts a run whose
# node or pool went away (with --resume); one that failed by itself is not retried.
#
# Set DRY_RUN=1 to print the commands without queueing. Run `uv sync --frozen` first:
# the tasks run uv with --no-sync.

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
        resources=(--gpus 1 --time-request 1h30m)
        setup=(--total-tokens 1000341504 --global-batch-tokens 1048576
            --warmup-steps 100 --decay-fraction 0.2 --eval-every-steps 239
            --ckpt-every-steps 1000)
        ;;
    30b)
        resources=(--gpus 8 --time-request 4h45m)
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

# Runs HQ already has waiting or running: they have no log until they start
export HQ_SERVER_DIR=${HQ_SERVER_DIR:-$HOME/.local/var/hq/server}
queued=$(hq job list --filter waiting,running --output-mode json |
    python3 -c 'import json, sys; print("\n".join(j["name"] for j in json.load(sys.stdin)))')

for name in "${names[@]}"; do
    run=regmix-${SCALE,,}-$TOKENS-$name$SEED_SUFFIX$VARIANT
    recipe=recipes/regmix/$SET/$name-$TOKENS$SEED_SUFFIX

    # -hq<job>.<attempt>.out from HQ, -<job>.out from an earlier sbatch submit (not
    # -*.out, which would also match this run's -seedN variants)
    if compgen -G "logs/$run-hq[0-9]*.out" > /dev/null ||
        compgen -G "logs/$run-[0-9]*.out" > /dev/null; then
        echo "skip $run: it already has a log"
        continue
    fi

    if grep -qxF "$run" <<<"$queued"; then
        echo "skip $run: already queued"
        continue
    fi

    if [[ ! -f $CACHE/mix-and-match/$recipe/recipe.json ]]; then
        echo "skip $run: $recipe is not cached yet" >&2
        continue
    fi

    command=(scripts/hq-submit-train.sh "${resources[@]}" --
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
