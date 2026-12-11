#!/bin/bash
#SBATCH --job-name=aqrl_20261204-155811_27d9f3_one_item
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0040/results/jobs/20261204-155811_27d9f3_one_item.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash -lc 'cd /login2-data/leesangjun/SJ/actquant/rloop && timeout 900 bash -lc '"'"'bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/deployment_cap_gain_replay.py --archive qwen-genome --round 1 --smoke"'"'"''
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
