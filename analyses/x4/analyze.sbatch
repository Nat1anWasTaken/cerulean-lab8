#!/usr/bin/env bash
#SBATCH --job-name=x4-analyze
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --exclude=25a-hgpn[007,008,123,141,162,168,173-177]
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=00:40:00
#SBATCH --output=/work/u9216411/acd115198/lab8-stage1/analyses/x4/logs/%x-%j.out
# X4: CPU analysis of route_counts.py outputs (a 1-GPU allocation only to get a compute node).
# Extra args go to analyze.py (e.g. --extra d2=...:run1,run2); REPORT names the outputs.
set -euo pipefail
X=/work/u9216411/acd115198/lab8-stage1/analyses/x4
CODE=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/moe-x4-dynamic-compute/analyses/x4
PY=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/exp-moe/.venv/bin/python
REPORT=${REPORT:-report}
export OMP_NUM_THREADS=12 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
PYTHONPATH=/work/u9216411/acd115198/lab8-stage1/analyses/heldout/wt/src-a799f3c $PY $CODE/analyze.py \
  --out-dir $X/out --data /work/u9216411/acd115198/lab8-stage1/analyses/heldout/data/heldout.npz \
  --report $X/$REPORT.txt --json $X/$REPORT.json "$@"
