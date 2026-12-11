#!/bin/bash
#SBATCH --job-name=aqrl_20261204-180055_4558f4_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0032/results/jobs/20261204-180055_4558f4_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t17_passage_order_v2.py --arm fp16 --budget fp16 --dtype float16 --seed 95 --start 96 --end 128 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0032/results/ref_fp16'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
