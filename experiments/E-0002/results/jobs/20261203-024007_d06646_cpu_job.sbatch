#!/bin/bash
#SBATCH --job-name=fl_20261203-024007_d06646_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0002/results/jobs/20261203-024007_d06646_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0002_score.py --rows finals:13 --limit 1 --out save/rloop_e0002/smoke_finals13.jsonl'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
