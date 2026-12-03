#!/usr/bin/env bash
#SBATCH --job-name=x3-debug
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --exclude=25a-hgpn[007,008,123,141,162,168,173-177]
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/work/u9216411/acd115198/lab8-stage1/analyses/x3/logs/%x-%j.out
set -euo pipefail
H=/work/u9216411/acd115198/lab8-stage1/analyses/heldout
PY=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/exp-moe/.venv/bin/python
S=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/moe-x3-misrouting/scripts/x3/misroute.py
module purge; module load cuda/13.0
export PYTHONUNBUFFERED=1 HF_HOME=/work/u9216411/acd115198/.cache/hf
hostname; nvidia-smi -L
PYTHONPATH=$H/wt/src-a799f3c $PY $S --checkpoint /work/u9216411/acd115198/lab8-stage1/b1/checkpoints/moe-b1-sigmoid-lossfree-s-10b-seed0/step-19073 \
  --data $H/data/heldout.npz --out /work/u9216411/acd115198/lab8-stage1/analyses/x3/debug/b1s0.npz --name debug --rows 16 --targets 2048 --layers 0,6,11
