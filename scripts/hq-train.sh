#!/usr/bin/env bash
# One training run as a HyperQueue task: the environment scripts/train.sbatch sets up, then
# torchrun on the GPUs HQ gave this task. Queue it with scripts/hq-submit-train.sh, which
# passes the train.py arguments through.
#
# HQ restarts a task whose worker was lost (node fault, pool job hitting its --time). The
# restart has the same arguments, and train.py refuses to start over a run directory that
# already holds checkpoints, so this adds --resume whenever the run has one.
set -euo pipefail
exec 2>&1

# sbatch passes BASH_ENV (Lmod's init) down to the worker; source it if it got lost
type module &>/dev/null || source /etc/profile.d/lmod.sh
module purge
module load cuda/13.0

export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS=4
export WANDB_MODE="${WANDB_MODE:-online}"
export PYTHONUNBUFFERED=1
# S3 keys from the flock profile, which renews them; see scripts/train.sbatch
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE=flock
export AWS_ENDPOINT_URL=https://s3.flock.cerulean.works
# Each task is a --standalone torchrun on one node; see scripts/train.sbatch
export NCCL_SOCKET_IFNAME=lo

args=("$@")
run_name="" output_dir=checkpoints resume=0
for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
        --run-name) run_name=${args[i + 1]} ;;
        --run-name=*) run_name=${args[i]#*=} ;;
        --output-dir) output_dir=${args[i + 1]} ;;
        --output-dir=*) output_dir=${args[i]#*=} ;;
        --resume) resume=1 ;;
    esac
done
# The same test as PretrainedCheckpointer.latest: any step-<N> directory (a save still in
# progress is step-<N>.partial and does not count)
if (( ! resume )) && [[ -n $run_name ]] &&
    compgen -G "$output_dir/$run_name/step-*" | grep -E '/step-[0-9]+$' >/dev/null; then
    echo "$output_dir/$run_name holds a checkpoint, adding --resume"
    args+=(--resume)
fi

gpus=$(tr ',' '\n' <<<"$CUDA_VISIBLE_DEVICES" | wc -l)
commit=$(git rev-parse --short HEAD)
echo "hq task $HQ_JOB_ID.$HQ_TASK_ID (attempt ${HQ_INSTANCE_ID:-?}) in slurm job $SLURM_JOB_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, CPUs $HQ_CPUS, commit $commit"
if [[ -n ${HQ_SUBMIT_COMMIT:-} && $HQ_SUBMIT_COMMIT != "$commit" ]]; then
    echo "warning: queued at commit $HQ_SUBMIT_COMMIT, but the checkout is now at $commit"
fi
echo "args: ${args[*]}"
# The task can see every GPU on the node; CUDA uses only these
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"

# --no-sync: tasks on one node start at the same time, and uv syncing the shared .venv
# from several of them at once would race. Run `uv sync --frozen` before queueing
exec uv run --frozen --no-sync torchrun --standalone --nproc_per_node="$gpus" \
    train.py "${args[@]}"
