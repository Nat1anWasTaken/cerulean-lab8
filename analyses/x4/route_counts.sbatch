#!/usr/bin/env bash
#SBATCH --job-name=x4-route-counts
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --exclude=25a-hgpn[007,008,123,141,162,168,173-177]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/work/u9216411/acd115198/lab8-stage1/analyses/x4/logs/%x-%j.out
# X4: run route_counts.py on every item of queue file $1 (name|checkpoint|commit|routing|extra args),
# 8 GPU workers pulling from the queue (mkdir locks), each pinned to a quarter of its GPU's NUMA node.
set -euo pipefail
X=/work/u9216411/acd115198/lab8-stage1/analyses/x4
H=/work/u9216411/acd115198/lab8-stage1/analyses/heldout
CODE=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/moe-x4-dynamic-compute/analyses/x4
PY=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/exp-moe/.venv/bin/python
QUEUE=$(realpath "$1"); DATA=$H/data/heldout.npz; OUT=$X/out
module purge; module load cuda/13.0
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
LOCKS=$X/logs/locks-$SLURM_JOB_ID; mkdir -p $LOCKS $OUT
ALLOWED=$(taskset -pc $$ | awk -F': ' '{print $2}')
echo "job $SLURM_JOB_ID on $(hostname), cpus $ALLOWED, $(wc -l <$QUEUE) items"
cpus_of_node() { $PY - "$ALLOWED" "$1" <<'PY'
import sys
def parse(s):
    out=[]
    for part in s.split(','):
        a,_,b=part.partition('-'); out+=range(int(a),int(b or a)+1)
    return out
allowed=set(parse(sys.argv[1])); node=parse(open(f'/sys/devices/system/node/node{sys.argv[2]}/cpulist').read().strip())
print(' '.join(str(c) for c in node if c in allowed))
PY
}
mapfile -t BUS < <(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader)
worker() {
  local g=$1 bus node cpus mine
  bus=$(echo "${BUS[$g]}" | tr 'A-F' 'a-f' | sed -E 's/^[0-9a-f]{4}([0-9a-f]{4}:)/\1/')
  node=$(cat /sys/bus/pci/devices/$bus/numa_node 2>/dev/null || echo $((g/4)))
  [[ $node -lt 0 ]] && node=$((g/4))
  cpus=($(cpus_of_node $node))
  local per=$(( ${#cpus[@]} / 4 )) slot=$(( g % 4 ))
  mine=$(echo ${cpus[@]:$((slot*per)):$per} | tr ' ' ',')
  echo "gpu $g bus $bus numa $node cpus $mine"
  while IFS='|' read -r name ckpt commit routing extra; do
    [[ -z "$name" ]] && continue
    mkdir $LOCKS/"$name" 2>/dev/null || continue
    [[ -f $OUT/"$name".json ]] && continue
    args=(); [[ -n "$routing" ]] && args=(--routing "$routing")
    echo "gpu $g start $name"
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$H/wt/src-$commit taskset -c "$mine" \
      $PY $CODE/route_counts.py --checkpoint "$ckpt" --data $DATA --out $OUT/"$name".npz --name "$name" "${args[@]}" $extra \
      > $X/logs/run-"$name".log 2>&1 && echo "gpu $g done $name: $(tail -1 $X/logs/run-"$name".log | cut -c1-300)" || echo "gpu $g FAILED $name (see logs/run-$name.log)"
  done < $QUEUE
}
for g in $(seq 0 $((SLURM_GPUS_ON_NODE-1))); do worker $g & done
wait
echo "all done"
