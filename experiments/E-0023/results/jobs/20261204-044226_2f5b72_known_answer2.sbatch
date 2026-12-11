#!/bin/bash
#SBATCH --job-name=aqrl_20261204-044226_2f5b72_known_answer2
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/jobs/20261204-044226_2f5b72_known_answer2.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=16G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u /NAS/SJ/actquant/rloop/experiments/E-0023/code/analyze.py --exp /NAS/SJ/actquant/rloop/experiments/E-0023 --known_only'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
