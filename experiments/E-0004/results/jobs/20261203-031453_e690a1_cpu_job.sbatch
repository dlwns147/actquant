#!/bin/bash
#SBATCH --job-name=fl_20261203-031453_e690a1_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0004/results/jobs/20261203-031453_e690a1_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'E4_NR=200 python3 -u tests/rloop/e0004_cluster_boot.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0004/results/fix1_smoke2'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
