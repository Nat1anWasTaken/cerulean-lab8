#!/usr/bin/env bash
#SBATCH --job-name=r2-fix-check
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --exclude=25a-hgpn[007,008,123,141,162,168,173-177]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=/work/u9216411/acd115198/lab8-stage1/r2/fix-check/logs/%x-%j.out
# R2 layer-0 fix check, for each run name given: route_check.py over every saved checkpoint
# (weights-step-* and step-*, in step order), then the held-out LM loss of its final step-*
# (the Stage 1 held-out scorer). $SRC: an export of the training commit's src/ (default bb0bdfe)
#   sbatch fix_check.sbatch <run-name> [<run-name> ...]
# About 100 s per checkpoint (26 for a 2.5B run): give each run a job of its own
set -euo pipefail
R2=/work/u9216411/acd115198/lab8-stage1/r2
OUT=$R2/fix-check
H=/work/u9216411/acd115198/lab8-stage1/analyses/heldout
PY=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/exp-moe/.venv/bin/python
SRC=${SRC:-$R2/src-bb0bdfe}
CODE=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/moe-r2-autonomy-of-experts/analyses/r2-collapse
module purge; module load cuda/13.0
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=$R2/cache/triton
echo "job $SLURM_JOB_ID on $(hostname), src $SRC"; nvidia-smi --query-gpu=name --format=csv,noheader
mkdir -p $OUT/heldout
for run in "$@"; do
  CK=$R2/checkpoints/$run
  ckpts=($(ls -d $CK/weights-step-* $CK/step-* | awk -F'step-' '{print $NF, $0}' | sort -n | cut -d' ' -f2))
  final=$(ls -d $CK/step-* | awk -F'step-' '{print $NF, $0}' | sort -n | tail -1 | cut -d' ' -f2)
  echo "$run: ${#ckpts[@]} checkpoints, final $final"
  PYTHONPATH=$SRC $PY $H/eval_heldout.py --checkpoint "$final" --data $H/data/heldout.npz \
    --out $OUT/heldout/$run.json --name "$run"
  PYTHONPATH=$SRC $PY $CODE/route_check.py --data $H/data/heldout.npz --no-train-mode \
    --out $OUT/route_check-$run.json "${ckpts[@]}"
done
