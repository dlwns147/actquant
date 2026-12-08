#!/bin/bash
#SBATCH --job-name=fl_20261203-053525_6d155a_cpu_job
#SBATCH --output=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0002/results/jobs/20261203-053525_6d155a_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /home1/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /home1/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0002_analyze.py /home1/leesangjun/SJ/actquant/rloop/experiments/E-0002/results/analysis'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
