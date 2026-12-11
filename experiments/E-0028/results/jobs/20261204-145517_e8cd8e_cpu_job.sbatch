#!/bin/bash
#SBATCH --job-name=aqrl_20261204-145517_e8cd8e_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0028/results/jobs/20261204-145517_e8cd8e_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0028_swap2.py --arm donors --donors /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0028/results/rows_v1/donors.jsonl --start 0 --n 1 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0028/results/rows_v1/x && python3 -u tests/rloop/e0028_swap2.py --arm key_lean --donors /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0028/results/rows_v1/donors.jsonl --layouts apart,together --start 0 --n 1 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0028/results/rows_v1/smoke_key_lean.jsonl'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
