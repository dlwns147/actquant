#!/bin/bash
#SBATCH --job-name=aqrl_20261204-124553_85abcb_e0029_sanity_fix1
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/results/jobs/20261204-124553_85abcb_e0029_sanity_fix1.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0029_census.py --mode sanity --out /NAS/SJ/actquant/rloop/experiments/E-0029/results'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
