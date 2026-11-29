#!/usr/bin/env bash
# Queue a training run on the HyperQueue server. It runs in whichever pool has room for it:
# one the server's allocation queue starts by itself (`hq alloc list`), or one submitted by
# hand with ~/.local/opt/hyperqueue/hq-pool.sbatch:
#
#   scripts/hq-submit-train.sh --gpus 1 --time-request 6h -- \
#       --recipe s3://mix-and-match/recipes/dolma-v1_7-30b --model-size 150M \
#       --total-tokens 30001856512 --eval paloma@val --run-name 150M-baseline
#
# Everything after -- goes to train.py, as with scripts/train.sbatch.
# --gpus         whole GPUs on one node (1-8), each with 12 CPUs and 120 GB of host memory
#                from the NUMA node the GPUs are on. Default 1
# --time-request how long the run needs. HQ starts it only in a pool with at least that
#                long left, so it is not cut off at the pool's --time. Required
#
# Logs go to logs/<run-name>-hq<job>.<attempt>.out, one file per attempt: HQ starts the
# task again (with --resume, see scripts/hq-train.sh) if its node or pool goes away, up to
# 3 times. A run that fails on its own (exit code != 0) is not retried.
set -euo pipefail

usage="usage: scripts/hq-submit-train.sh [--gpus N] --time-request DURATION -- <train.py arguments>"
gpus=1 time_request=""
while (( $# )); do
    case "$1" in
        --gpus) gpus=$2; shift 2 ;;
        --time-request) time_request=$2; shift 2 ;;
        --) shift; break ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done
if [[ -z $time_request ]] || ! [[ $gpus =~ ^[1-8]$ ]]; then
    echo "$usage" >&2
    exit 2
fi

run_name=""
for ((i = 1; i <= $#; i++)); do
    case "${!i}" in
        --run-name) j=$((i + 1)); run_name=${!j} ;;
        --run-name=*) run_name=${!i#*=} ;;
    esac
done
if [[ -z $run_name ]]; then
    echo "train.py needs --run-name" >&2
    exit 2
fi

cd "$(git rev-parse --show-toplevel)"
mkdir -p logs
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    echo "warning: uncommitted changes; the task runs whatever is checked out when it starts"
fi
export HQ_SERVER_DIR=${HQ_SERVER_DIR:-$HOME/.local/var/hq/server}

# compact!: take the GPUs and CPUs from as few NUMA nodes as possible and, through the
# worker's coupling, from the same ones; wait for that rather than split. --pin taskset
# keeps the task on those CPUs. Logs stdout and stderr together (hq-train.sh merges them);
# the .err file only catches HQ failing to start the script at all
exec hq submit \
    --name "$run_name" \
    --resource "gpus/nvidia=$gpus compact!" \
    --cpus "$((12 * gpus)) compact!" \
    --resource "mem=$((120000 * gpus))" \
    --pin taskset \
    --time-request "$time_request" \
    --crash-limit 3 \
    --env "HQ_SUBMIT_COMMIT=$(git rev-parse --short HEAD)" \
    --stdout "logs/$run_name-hq%{JOB_ID}.%{INSTANCE_ID}.out" \
    --stderr "logs/$run_name-hq%{JOB_ID}.%{INSTANCE_ID}.err" \
    -- scripts/hq-train.sh "$@"
