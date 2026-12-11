#!/bin/bash
#SBATCH --job-name=fl_20261203-011750_56df66_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/jobs/20261203-011750_56df66_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'SMOKE=1 SKIP_RESCORE=1 HASH_CACHE=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/v3_hash_cache python3 -u tests/rloop/e0001_inventory_v3.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/smoke_v3'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
