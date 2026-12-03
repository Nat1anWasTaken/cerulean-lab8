#!/usr/bin/env bash
#SBATCH --job-name=x3-byk
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --exclude=25a-hgpn[007,008,123,141,162,168,173-177]
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=/work/u9216411/acd115198/lab8-stage1/analyses/x3/logs/%x-%j.out
X=/work/u9216411/acd115198/lab8-stage1/analyses/x3
/work/u9216411/acd115198/orca-workspaces/cerulean-lab8/exp-moe/.venv/bin/python /work/u9216411/acd115198/orca-workspaces/cerulean-lab8/moe-x3-misrouting/scripts/x3/by_k.py $X/out $X/groups.json > $X/by_k.txt
