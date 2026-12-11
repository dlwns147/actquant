#!/bin/bash
#SBATCH --job-name=fl_20261203-055911_9f41fb_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results/jobs/20261203-055911_9f41fb_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/code/archive_e0012.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0012/results /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results && python3 -u /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/code/analyze.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results/e0012_inputs'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
