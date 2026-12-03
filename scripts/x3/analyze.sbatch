#!/usr/bin/env bash
#SBATCH --job-name=x3-analyze
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --exclude=25a-hgpn[007,008,123,141,162,168,173-177]
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=/work/u9216411/acd115198/lab8-stage1/analyses/x3/logs/%x-%j.out
set -euo pipefail
X=/work/u9216411/acd115198/lab8-stage1/analyses/x3
PY=/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/exp-moe/.venv/bin/python
$PY /work/u9216411/acd115198/orca-workspaces/cerulean-lab8/moe-x3-misrouting/scripts/x3/analyze.py \
  --out-dir $X/out --quality ${QUALITY:-$X/../x5/quality.json} --heldout $X/../heldout/summary.tsv \
  --groups ${GROUPS_FILE:-$X/groups.json} --summary $X/${TAG:-summary}.json > $X/${TAG:-summary}.txt
echo done
