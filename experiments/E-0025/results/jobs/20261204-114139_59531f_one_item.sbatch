#!/bin/bash
#SBATCH --job-name=aqrl_20261204-114139_59531f_one_item
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0025/results/jobs/20261204-114139_59531f_one_item.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash -lc 'timeout 900 bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/task_tradeoff_split.py --selftest --smoke-pair /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/runs/grid344/grid344.jsonl /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/runs/knap7/knap7.jsonl --task json_kv --limit 1"'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
