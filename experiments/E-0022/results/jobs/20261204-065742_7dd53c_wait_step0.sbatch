#!/bin/bash
#SBATCH --job-name=aqrl_20261204-065742_7dd53c_wait_step0
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/jobs/20261204-065742_7dd53c_wait_step0.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash experiments/E-0022/code/wait_step0.sh
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
