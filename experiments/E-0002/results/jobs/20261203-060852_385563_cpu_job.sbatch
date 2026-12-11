#!/bin/bash
#SBATCH --job-name=fl_20261203-060852_385563_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0002/results/jobs/20261203-060852_385563_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10,cpu-max16,cpu-max24
#SBATCH --qos=nogpu
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0002/code/e0002_fix1.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0002'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
