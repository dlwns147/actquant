#!/bin/bash
#SBATCH --job-name=aqrl_20261204-032646_c47342_step0
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/jobs/20261204-032646_c47342_step0.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0013b_build.py /NAS/SJ/actquant/rloop/experiments/E-0022/results --max_m 100'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
