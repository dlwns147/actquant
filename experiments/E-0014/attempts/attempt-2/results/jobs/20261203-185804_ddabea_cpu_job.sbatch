#!/bin/bash
#SBATCH --job-name=fl_20261203-185804_ddabea_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/results/jobs/20261203-185804_ddabea_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/code/e0014_exclusive_wins_v2.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/results/full_r1 10000'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
