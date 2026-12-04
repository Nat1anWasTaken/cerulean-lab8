#!/usr/bin/env bash
# Run several independent jobs side by side in one allocation, e.g. the three values of
# a tuning sweep, so they wait in the queue once instead of once each. Each line of the
# jobs file is one job: the number of GPUs it gets, then a Python script and its
# arguments, run as `torchrun --standalone --nproc_per_node=<gpus> <script> <args>`:
#
#   # sweep.jobs: blank lines and lines starting with # are skipped; arguments are
#   # split like a shell command line, so quote values that hold spaces
#   1 train.py --run-name moe-b1-sigmoid-lossfree-s-2.5b-rate1e-4 ... --bias-rate 1e-4
#   1 train.py --run-name moe-b1-sigmoid-lossfree-s-2.5b-rate1e-3 ... --bias-rate 1e-3
#   2 train.py --run-name moe-b1-sigmoid-lossfree-s-2.5b-rate1e-2 ... --bias-rate 1e-2
#
#   mkdir -p logs
#   PATH=/work/u9216411/acd115198/tools/uv-aarch64:$PATH sbatch \
#       --job-name=b1-sweep --partition=gb200_72gpu --gpus-per-node=GB200:4 \
#       --cpus-per-task=128 --mem=800G --time=... scripts/pack.sbatch sweep.jobs
#
# Request the sum of the lines' GPUs (more lines than fit at once also work: srun holds
# the extra ones until a running job ends and frees its GPUs). One node only.
#
# Isolation: each job is its own Slurm job step, so Slurm confines it to its own GPUs,
# its share of the CPUs and memory (split in proportion to its GPUs), and the step fails
# or is cancelled on its own without taking the others down. Each job also gets its own
# compile caches and its own log, logs/<job name>-<job id>-<line>[-<run name>].out. What
# stays shared and must differ per line is up to you: give every job its own --run-name,
# so checkpoints, Flock runs and logs never collide.
#
# The job ends when every line has ended, and exits 1 if any of them failed; the summary
# at the end of logs/<job name>-<job id>.out lists each line's exit code. Set --time for
# the slowest line, since a fast line's GPUs sit idle until the others finish.
#SBATCH --job-name=pack
#SBATCH --account=ACD115198
# No partition here: pass --partition or set SBATCH_PARTITION when submitting
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=H200:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo "usage: sbatch [sbatch options] scripts/pack.sbatch <jobs file>" >&2
    exit 2
fi
JOBS_FILE=$1

module purge
module load cuda/13.0

export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS=4
export WANDB_MODE="${WANDB_MODE:-online}"
export PYTHONUNBUFFERED=1
# Every job stays on this node (torchrun --standalone), so loopback is enough for NCCL's
# bootstrap; on IPoIB it never completes (see train.sbatch)
export NCCL_SOCKET_IFNAME=lo

# S3 and GB200 setup, the same as in train.sbatch: renewable keys from the flock
# profile, and on aarch64 a venv of its own and a copy of the AWS config that points at
# that venv's flock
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

# Sync the venv once, before any job starts. The jobs then run with --no-sync: several
# `uv run`s syncing the same venv at once can break each other's imports
uv sync --frozen

# Parse the jobs file up front, so a bad line fails the job before anything runs
TOTAL_GPUS=$SLURM_GPUS_ON_NODE
lines=() gpus=() argvs=()
lineno=0
while IFS= read -r line || [[ -n "$line" ]]; do
    lineno=$((lineno + 1))
    [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
    read -r g rest <<<"$line"
    if ! [[ "$g" =~ ^[1-9][0-9]*$ ]] || ((g > TOTAL_GPUS)); then
        echo "$JOBS_FILE:$lineno: GPU count must be 1..$TOTAL_GPUS, got '$g'" >&2
        exit 2
    fi
    if [[ -z "$rest" ]]; then
        echo "$JOBS_FILE:$lineno: no script given" >&2
        exit 2
    fi
    lines+=("$lineno") gpus+=("$g") argvs+=("$rest")
done <"$JOBS_FILE"
if ((${#lines[@]} == 0)); then
    echo "$JOBS_FILE: no jobs" >&2
    exit 2
fi

echo "job $SLURM_JOB_ID on $(hostname), $TOTAL_GPUS GPUs, $SLURM_CPUS_ON_NODE CPUs," \
    "commit $(git rev-parse --short HEAD), ${#lines[@]} jobs from $JOBS_FILE"

CACHE_ROOT=$(mktemp -d -p "${TMPDIR:-/tmp}" "pack-$SLURM_JOB_ID.XXXXXX")
pids=() logs=()
for i in "${!lines[@]}"; do
    g=${gpus[i]}
    eval "argv=(${argvs[i]})"
    run_name=""
    for ((k = 0; k < ${#argv[@]} - 1; k++)); do
        [[ "${argv[k]}" == --run-name ]] && run_name=-${argv[k + 1]}
    done
    log="logs/$SLURM_JOB_NAME-$SLURM_JOB_ID-${lines[i]}$run_name.out"
    cpus=$((SLURM_CPUS_ON_NODE * g / TOTAL_GPUS))
    # Memory is split only when the job was given --mem (SLURM_MEM_PER_NODE); with
    # --mem-per-gpu or --mem-per-cpu, Slurm already sizes each step by its GPUs or CPUs
    mem_opt=()
    if [[ -n "${SLURM_MEM_PER_NODE:-}" ]]; then
        mem_opt=(--mem="$((SLURM_MEM_PER_NODE * g / TOTAL_GPUS))M")
    fi
    echo "line ${lines[i]}: $g GPUs, $cpus CPUs, ${mem_opt[*]:-memory by GPU/CPU} -> $log"
    echo "  ${argv[*]}"
    # --exact: the step gets only what it asks for, so the next one can start beside it
    TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/${lines[i]}/inductor" \
        TRITON_CACHE_DIR="$CACHE_ROOT/${lines[i]}/triton" \
        srun --exact --nodes=1 --ntasks=1 --gpus="$g" --cpus-per-task="$cpus" "${mem_opt[@]}" \
        --output="$log" \
        bash -c 'echo "step $SLURM_STEP_ID on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
                 exec uv run --frozen --no-sync torchrun --standalone \
                     --nproc_per_node="$0" "$@"' "$g" "${argv[@]}" &
    pids+=($!) logs+=("$log")
done

failed=0
echo "summary:"
for i in "${!pids[@]}"; do
    if wait "${pids[i]}"; then rc=0; else rc=$?; failed=1; fi
    echo "  line ${lines[i]}: exit $rc  ${logs[i]}"
done
rm -rf "$CACHE_ROOT"
exit "$failed"
