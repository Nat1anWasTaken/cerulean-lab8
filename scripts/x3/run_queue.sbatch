#!/usr/bin/env bash
#SBATCH --job-name=x3-misroute
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --exclude=25a-hgpn[007,008,123,141,162,168,173-177]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=/work/u9216411/acd115198/lab8-stage1/analyses/x3/logs/%x-%j.out
# Score every checkpoint in $1 (a queue file from make_queue.py), one python process per checkpoint,
# 8 GPU workers pulling from the queue (mkdir locks), each pinned to CPUs on its GPU's NUMA node.
set -euo pipefail
H=/work/u9216411/acd115198/lab8-stage1/analyses/heldout
PY=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/exp-moe/.venv/bin/python
X=/work/u9216411/acd115198/lab8-stage1/analyses/x3
S=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/moe-x3-misrouting/scripts/x3/misroute.py
QUEUE=$(realpath "$1"); DATA=$H/data/heldout.npz; OUT=${OUT:-$X/out}
export HF_HOME=/work/u9216411/acd115198/.cache/hf
module purge; module load cuda/13.0
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
LOCKS=$X/logs/locks-$(basename $QUEUE .txt); mkdir -p $LOCKS $OUT
ALLOWED=$(taskset -pc $$ | awk -F': ' '{print $2}')
echo "job $SLURM_JOB_ID on $(hostname), cpus $ALLOWED, $(wc -l <$QUEUE) items"
# CPUs of a NUMA node that this job may use, as a list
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
  # 4 GPUs share a NUMA node: give each a quarter of its CPUs
  local per=$(( ${#cpus[@]} / 4 )) slot=$(( g % 4 ))
  mine=$(echo ${cpus[@]:$((slot*per)):$per} | tr ' ' ',')
  echo "gpu $g bus $bus numa $node cpus $mine"
  while IFS='|' read -r name ckpt commit routing; do
    [[ -z "$name" ]] && continue
    mkdir $LOCKS/"$name" 2>/dev/null || continue
    [[ -f $OUT/"$name".json ]] && continue
    echo "gpu $g start $name"
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$H/wt/src-$commit taskset -c "$mine" \
      $PY $S --checkpoint "$ckpt" --data $DATA --out $OUT/"$name".npz --name "$name" --rows 16 --targets 16384 --m-rand 32 --m-swap 32 \
      > $X/logs/run-"$name".log 2>&1 && echo "gpu $g done $name: $(tail -1 $X/logs/run-"$name".log | cut -c1-300)" || echo "gpu $g FAILED $name (see logs/run-$name.log)"
  done < $QUEUE
}
for g in $(seq 0 $((SLURM_GPUS_ON_NODE-1))); do worker $g & done
wait
echo "all done"
