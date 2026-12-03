#!/usr/bin/env bash
#SBATCH --job-name=x2-diagnostics
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --exclude=25a-hgpn[007,008,123,141,162,168,173-177]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=/work/u9216411/acd115198/lab8-stage1/analyses/x2/logs/%x-%j.out
# X2 routing diagnostics for every checkpoint in $1 (lines name|checkpoint|previous|commit|routing),
# one python process per checkpoint, 8 GPU workers pulling from the queue (mkdir locks), each
# one GPU each. EXTRA env: extra args for diagnostics.py.
set -euo pipefail
X=/work/u9216411/acd115198/lab8-stage1/analyses/x2
H=/work/u9216411/acd115198/lab8-stage1/analyses/heldout
CODE=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/moe-x2-diagnostics/analyses/x2
PY=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/exp-moe/.venv/bin/python
QUEUE=$(realpath "$1"); OUT=${OUT:-$X/out}; EXTRA=${EXTRA:-}
module purge; module load cuda/13.0
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
LOCKS=$X/logs/locks-$SLURM_JOB_ID; mkdir -p $LOCKS $OUT
echo "job $SLURM_JOB_ID on $(hostname), $(wc -l <$QUEUE) items"
worker() {
  local g=$1
  while IFS='|' read -r name ckpt prev commit routing; do
    [[ -z "$name" ]] && continue
    mkdir $LOCKS/"$name" 2>/dev/null || continue
    [[ -f $OUT/"$name".json ]] && continue
    extra=(); [[ -n "$routing" ]] && extra=(--routing "$routing")
    [[ -n "$prev" && -d "$prev" ]] && extra+=(--previous "$prev")
    echo "gpu $g start $name"
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$H/wt/src-$commit \
      $PY $CODE/diagnostics.py --checkpoint "$ckpt" --data $H/data/heldout.npz --out $OUT/"$name".json \
      --name "$name" "${extra[@]}" $EXTRA > $X/logs/diag-"$name".log 2>&1 \
      && echo "gpu $g done $name" || echo "gpu $g FAILED $name (see logs/diag-$name.log)"
  done < $QUEUE
}
for g in $(seq 0 $((SLURM_GPUS_ON_NODE-1))); do worker $g & done
wait
echo "all done"
