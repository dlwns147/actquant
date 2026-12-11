#!/bin/bash
#SBATCH --job-name=aqrl_20261204-140450_b1b562_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0030/results/jobs/20261204-140450_b1b562_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/t13_profile_diagnostic.py --cap 5.762 --smoke --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0030/results/smoke.json'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
