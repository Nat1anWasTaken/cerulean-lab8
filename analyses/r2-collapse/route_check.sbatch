#!/usr/bin/env bash
#SBATCH --job-name=r2-collapse-check
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --exclude=25a-hgpn[007,008,123,141,162,168,173-177]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/work/u9216411/acd115198/lab8-stage1/r2/collapse-check/logs/%x-%j.out
# R2 layer-0 collapse check: route_check.py over seed0's checkpoints (in step order) and seed1's
# final, with R2's training source (83fb39f) on PYTHONPATH
set -euo pipefail
OUT=/work/u9216411/acd115198/lab8-stage1/r2/collapse-check
CK=/work/u9216411/acd115198/lab8-stage1/r2/checkpoints
H=/work/u9216411/acd115198/lab8-stage1/analyses/heldout
PY=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/exp-moe/.venv/bin/python
CODE=$(dirname "$(realpath "$0")")
[[ -f $CODE/route_check.py ]] || CODE=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/moe-r2-autonomy-of-experts/analyses/r2-collapse
module purge; module load cuda/13.0
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader
S0=$CK/moe-r2-autonomy-of-experts-s-10b-seed0
S1=$CK/moe-r2-autonomy-of-experts-s-10b-seed1
ckpts=()
for s in 48 95 191 381 572; do ckpts+=($S0/weights-step-$s); done
for s in $(ls -d $S0/step-* | sed 's/.*step-//' | sort -n); do ckpts+=($S0/step-$s); done
ckpts+=($S1/step-2850 $S1/step-9500 $S1/step-19073)
cd $OUT
PYTHONPATH=$H/wt/src-83fb39f $PY $CODE/route_check.py --data $H/data/heldout.npz \
  --out $OUT/route_check.json --rows ${ROWS:-4} "${ckpts[@]}"
