#!/bin/bash
#SBATCH --job-name=aqrl_20261204-101743_be967e_fp16
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0027/results/jobs/20261204-101743_be967e_fp16.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t14_redund.py --arm fp16 --rung A --n 400 --plan-out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0027/results/plan_fp16.json --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0027/results/rows/fp16.jsonl'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
