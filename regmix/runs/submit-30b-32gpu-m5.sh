# 30B reference runs on 32 GPUs, regmix-submit.sh's 30b setup (train.py defaults) with the margin-5% recipes
DEP_FIT_CODE5=$1
common=(--nodes=4 --gpus-per-node=H200:8 --cpus-per-task=96 --mem=1000G --time=01:30:00 --exclude=25a-hgpn[123,141,173-177])
train=(--recipe-cache /work/u9216411/acd115198/recipe-cache --model-size 150M --micro-batch-size 8 --total-tokens 30001856512 --eval paloma@val --output-dir /work/u9216411/acd115198/checkpoints-regmix --seed 42)
sbatch --job-name=regmix-150m-30b-olmo-32gpu-m5-r2 "${common[@]}" scripts/train.sbatch --recipe /work/u9216411/acd115198/recipe-cache/mix-and-match/recipes/regmix/fit-a/olmo-30b-m5 "${train[@]}" --run-name regmix-150m-30b-olmo-32gpu-m5-r2
sbatch --job-name=regmix-150m-30b-fit-code5-32gpu-m5 --dependency=afterok:$DEP_FIT_CODE5 "${common[@]}" scripts/train.sbatch --recipe /work/u9216411/acd115198/recipe-cache/mix-and-match/recipes/regmix/fit-a/fit-code5-30b-m5 "${train[@]}" --run-name regmix-150m-30b-fit-code5-32gpu-m5
