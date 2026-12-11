#!/bin/bash
#SBATCH --job-name=fl_20261203-034051_6bca8c_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0002/results/jobs/20261203-034051_6bca8c_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0002_analyze.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0002/results/analysis --fixtures-only'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
