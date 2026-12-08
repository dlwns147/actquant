#!/bin/bash
#SBATCH --job-name=fl_20261203-045834_16c9c6_cpu_job
#SBATCH --output=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0010/results/jobs/20261203-045834_16c9c6_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /home1/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /home1/leesangjun/sbatch/actquant/cpu_job.sh 'E10_NR=200 python3 -u tests/rloop/e0010_panel_memory.py /home1/leesangjun/SJ/actquant/rloop/experiments/E-0010/results/smoke_r1'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
