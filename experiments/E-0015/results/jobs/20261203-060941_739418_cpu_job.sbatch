#!/bin/bash
#SBATCH --job-name=fl_20261203-060941_739418_cpu_job
#SBATCH --output=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0015/results/jobs/20261203-060941_739418_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /home1/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /home1/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u /home1/leesangjun/SJ/actquant/rloop/experiments/E-0015/code/e0015_decompose.py /home1/leesangjun/SJ/actquant/rloop/experiments/E-0012/results /home1/leesangjun/SJ/actquant/rloop/experiments/E-0015/results'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
