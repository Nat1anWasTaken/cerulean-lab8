#!/usr/bin/env bash
# Compiles one recipe per RegMix mixture (src.regmix.sample's <name>.json files) with
# src.regmix.compile, which opens Dolma's 19 sources once for all of them, then copies
# each recipe to the recipe cache so the proxies read /work instead of S3:
#
#   mkdir -p logs
#   sbatch scripts/regmix-compile.sbatch regmix/mixtures-a [SEED] [NAME ...]
#
#   # split 513 mixtures over 8 jobs: job i compiles every 8th mixture from the i-th
#   for i in $(seq 0 7); do PART=$i/8 sbatch scripts/regmix-compile.sbatch regmix/mixtures-a; done
#
# Recipes go to s3://mix-and-match/recipes/regmix/<dir name>/<mixture>-<TOKENS>[-seed<SEED>].
# TOKENS is 1b (default: 1,000,341,504 = 954 steps of 1,048,576, the proxies) or 30b
# (30,001,856,512 = 7153 steps of 4,194,304). Recipes that already exist are not
# compiled again, and cached ones not copied again, so the job can be resubmitted.
#
# The cache: every recipe samples from every scored fragment of the sources it uses,
# so all of them read the same Lance data files, already in the cache from
# dolma-v1_7-30b-lance (~376 GB). Each recipe then only adds its selection files.
#SBATCH --job-name=regmix-compile
#SBATCH --account=ACD115198
# No partition here: pass --partition or set SBATCH_PARTITION when submitting
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --exclude=25a-hgpn[123,141,173-177]
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

MIXTURES=${1:?usage: regmix-compile.sbatch MIXTURE_DIR [SEED] [NAME ...]}
SEED=${2:-42}
shift $(( $# >= 2 ? 2 : 1 ))
TOKENS=${TOKENS:-1b}

case $TOKENS in
    1b) TOTAL_TOKENS=1000341504 ;;
    30b) TOTAL_TOKENS=30001856512 ;;
    *) echo "TOKENS must be 1b or 30b" >&2; exit 1 ;;
esac

CACHE=${CACHE:-/work/u9216411/acd115198/recipe-cache}
SET=$(basename "$MIXTURES")
SUFFIX=-$TOKENS$([[ $SEED == 42 ]] && echo "" || echo "-seed$SEED")
PREFIX=s3://mix-and-match/recipes/regmix/$SET

# Same S3 setup as train.sbatch
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE=flock
export AWS_ENDPOINT_URL=https://s3.flock.cerulean.works

names=("$@")

if [[ ${#names[@]} -eq 0 ]]; then
    mapfile -t names < <(find "$MIXTURES" -maxdepth 1 -name '*.json' \
        ! -name sampling.json -printf '%f\n' | sed 's/\.json$//' | sort)
fi

# PART=i/n keeps every n-th name from the i-th
if [[ -n ${PART:-} ]]; then
    part=${PART%/*} parts=${PART#*/}
    kept=()

    for index in "${!names[@]}"; do
        (( index % parts == part )) && kept+=("${names[index]}")
    done

    names=("${kept[@]}")
fi

echo "compiling ${#names[@]} mixtures of $MIXTURES to $PREFIX/<name>$SUFFIX"

uv run --frozen python -m src.regmix.compile --mixtures "$MIXTURES" \
    --output-prefix "$PREFIX" --suffix "$SUFFIX" --seed "$SEED" \
    --total-tokens "$TOTAL_TOKENS" --names "${names[@]}"

status=0

for name in "${names[@]}"; do
    if [[ -f $CACHE/mix-and-match/recipes/regmix/$SET/$name$SUFFIX/recipe.json ]]; then
        continue
    fi

    uv run --frozen python -m src.recipe.cache \
        --recipe "$PREFIX/$name$SUFFIX" --cache "$CACHE" \
        || { echo "FAILED to cache $name$SUFFIX"; status=1; }
done

exit $status
