#!/usr/bin/env bash
# A pool of GPUs for HyperQueue: one HQ worker per node, which runs the tasks queued with
# scripts/hq-submit-train.sh until it has nothing to do. One Slurm job then carries many
# runs, each started and finished on its own:
#
#   mkdir -p logs
#   sbatch scripts/hq-pool.sbatch                       # 1 node, 8 H200, up to 24 h
#   sbatch --nodes=3 --time=12:00:00 scripts/hq-pool.sbatch
#
# The HQ server runs on 25a-lgn01 as the systemd user service hq-server.service; check it
# with `hq server info` and the workers with `hq worker list`. HQ_SERVER_DIR comes from
# ~/.config/fish/conf.d/hyperqueue.fish (scripts/hq-worker.sh falls back to the same path).
#
# Billing: Slurm bills the whole allocation for as long as the job runs, busy or not.
# - A worker exits after HQ_IDLE_TIMEOUT (default 10m) with no task, and when it loses the
#   server. The job ends once every node's worker has exited.
# - A node whose worker has exited stays in the job (and billed) until the last node's
#   worker exits too, so several nodes pay off only while the queue keeps them all busy.
#   Prefer one pool per node unless the queue is deep.
# - --time still caps the worst case: GPUs x wall time.
#
# Tasks ask for whole GPUs with 12 CPUs each, so keep the pool on whole nodes (8 GPUs,
# 96 CPUs): with fewer, Slurm may put all CPUs on one NUMA node and hq-worker.sh then
# cannot keep a task's CPUs next to its GPUs.
#SBATCH --job-name=hq-pool
#SBATCH --account=ACD115198
#SBATCH --partition=<h200-partition>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=H200:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=1000G
#SBATCH --time=24:00:00
#SBATCH --exclude=25a-hgpn[141,173-177]
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
echo "pool job $SLURM_JOB_ID on $SLURM_JOB_NODELIST, $SLURM_GPUS_ON_NODE GPUs per node"

# One worker per node, each holding all of its node's CPUs, GPUs and memory. srun returns
# once every node's worker has exited. --kill-on-bad-exit=0: a worker that fails on one
# node (exit code != 0) leaves the others running their tasks
srun --kill-on-bad-exit=0 scripts/hq-worker.sh
