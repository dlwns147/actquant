#!/bin/bash
#SBATCH --job-name=aqrl_20261204-031504_9bdde3_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0021/results/jobs/20261204-031504_9bdde3_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u -B tests/rloop/grid_cap_replay.py --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0021/results'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
