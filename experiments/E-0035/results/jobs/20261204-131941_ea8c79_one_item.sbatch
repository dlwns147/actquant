#!/bin/bash
#SBATCH --job-name=aqrl_20261204-131941_ea8c79_one_item
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0035/results/jobs/20261204-131941_ea8c79_one_item.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash -lc 'timeout 900 bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "set -o pipefail && pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && grep -qx '"'"'# T19_SMOKE_BEGIN'"'"' /NAS/SJ/actquant/rloop/experiments/E-0035/prereg.md && sed -n '"'"'/^# T19_SMOKE_BEGIN$/,/^# T19_SMOKE_END$/p'"'"' /NAS/SJ/actquant/rloop/experiments/E-0035/prereg.md | python3 -B -u -"'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
