#!/bin/bash
#SBATCH --job-name=fl_20261203-042319_7f07e0_e13_frame
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/jobs/20261203-042319_7f07e0_e13_frame.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0013_sample.py frame /NAS/SJ/actquant/rloop/experiments/E-0013/results/frame'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
