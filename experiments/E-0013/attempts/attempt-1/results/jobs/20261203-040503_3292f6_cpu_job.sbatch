#!/bin/bash
#SBATCH --job-name=fl_20261203-040503_3292f6_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/jobs/20261203-040503_3292f6_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0013_fresh_keys.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/fresh'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
