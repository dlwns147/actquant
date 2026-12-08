#!/bin/bash
#SBATCH --job-name=fl_20261202-210338_e35789_cpu_job
#SBATCH --output=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/jobs/20261202-210338_e35789_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /home1/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /home1/leesangjun/sbatch/actquant/cpu_job.sh 'SMOKE=1 SKIP_RESCORE=1 python3 -u tests/rloop/e0001_inventory_v2.py /home1/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/smoke_v2'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
