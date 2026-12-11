#!/bin/bash
#SBATCH --job-name=fl_20261203-042318_52b761_e13_fresh
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/jobs/20261203-042318_52b761_e13_fresh.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0013_fresh_keys.py /NAS/SJ/actquant/rloop/experiments/E-0013/results/fresh'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
