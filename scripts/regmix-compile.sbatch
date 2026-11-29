#!/usr/bin/env bash
# Compiles one recipe per RegMix mixture (src.regmix.sample's <name>.json files) and
# copies each to the recipe cache, so the proxies read /work instead of S3:
#
#   mkdir -p logs
#   sbatch scripts/regmix-compile.sbatch regmix/mixtures-a [SEED]
#
#   TOKENS=30b sbatch scripts/regmix-compile.sbatch regmix/mixtures-ref
#
# Recipes go to s3://mix-and-match/recipes/regmix/<dir name>/<mixture>-<TOKENS>[-seed<SEED>].
# TOKENS is 1b (default: 1,000,341,504 = 954 steps of 1,048,576, the proxies) or 30b
# (30,001,856,512 = 7153 steps of 4,194,304, stage 1's 150M reference runs). A mixture
# whose cached recipe.json already exists is skipped, so the job can be resubmitted.
#
# Why the cache: Flock S3 gives about 0.85 GB/s in total, and every recipe samples from
# nearly every shard of the 19 stores (about 190 GB). Read from S3 by hundreds of
# proxies at once, that would take days. Cached, the stores are copied once (the first
# recipe) and every later recipe only adds its small selection files.
#SBATCH --job-name=regmix-compile
#SBATCH --account=ACD115198
#SBATCH --partition=<h200-partition>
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

MIXTURES=${1:?usage: regmix-compile.sbatch MIXTURE_DIR [SEED]}
SEED=${2:-42}
TOKENS=${TOKENS:-1b}

case $TOKENS in
    1b) TOTAL_TOKENS=1000341504 ;;
    30b) TOTAL_TOKENS=30001856512 ;;
    *) echo "TOKENS must be 1b or 30b" >&2; exit 1 ;;
esac

PARALLEL=${PARALLEL:-4}
CACHE=${CACHE:-/work/u9216411/acd115198/recipe-cache}
SET=$(basename "$MIXTURES")
SUFFIX=-$TOKENS$([[ $SEED == 42 ]] && echo "" || echo "-seed$SEED")
export MIXTURES SEED TOTAL_TOKENS CACHE SET SUFFIX

# Same S3 setup as train.sbatch
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE=flock
export AWS_ENDPOINT_URL=https://s3.flock.cerulean.works

compile_one() {
    local name=$1
    local recipe=s3://mix-and-match/recipes/regmix/$SET/$name$SUFFIX

    if [[ -f $CACHE/mix-and-match/recipes/regmix/$SET/$name$SUFFIX/recipe.json ]]; then
        echo "skip $name$SUFFIX: already cached"
        return
    fi

    uv run --frozen python -m src.recipe.compilers.dolma_v1_7_weighted \
        --store-template 's3://mix-and-match/sources/dolma-v1_7-{source}-llama3' \
        --weights "$MIXTURES/$name.json" --seed "$SEED" \
        --total-tokens "$TOTAL_TOKENS" --output "$recipe" \
        > "logs/regmix-compile-$SET-$name$SUFFIX.log" 2>&1 \
        || { echo "FAILED $name$SUFFIX, see logs/regmix-compile-$SET-$name$SUFFIX.log"; return 1; }
    echo "compiled $name$SUFFIX"
}
export -f compile_one

names=$(find "$MIXTURES" -maxdepth 1 -name '*.json' ! -name sampling.json \
    -printf '%f\n' | sed 's/\.json$//' | sort)

# Compile in parallel (each mostly waits on S3), then cache one at a time: the first
# copies the stores' shards and the rest find them already there
status=0
echo "$names" | xargs -P "$PARALLEL" -I{} bash -c 'compile_one {}' || status=1

for name in $names; do
    if [[ -f $CACHE/mix-and-match/recipes/regmix/$SET/$name$SUFFIX/recipe.json ]]; then
        continue
    fi

    uv run --frozen python -m src.recipe.cache \
        --recipe "s3://mix-and-match/recipes/regmix/$SET/$name$SUFFIX" --cache "$CACHE" \
        || { echo "FAILED to cache $name$SUFFIX"; status=1; }
done

exit $status
