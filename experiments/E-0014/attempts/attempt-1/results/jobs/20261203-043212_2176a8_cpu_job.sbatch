#!/bin/bash
#SBATCH --job-name=fl_20261203-043212_2176a8_cpu_job
#SBATCH --output=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0014/results/jobs/20261203-043212_2176a8_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /home1/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /home1/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0014_exclusive_wins.py /home1/leesangjun/SJ/actquant/rloop/experiments/E-0014/results/full 10000'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
