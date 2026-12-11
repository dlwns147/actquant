#!/bin/bash
#SBATCH --job-name=fl_20261203-052732_22b22d_known_r1
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/jobs/20261203-052732_22b22d_known_r1.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0009_known.py --manifest /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/design/manifest.json --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/design/known_answer.json --B 500'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
