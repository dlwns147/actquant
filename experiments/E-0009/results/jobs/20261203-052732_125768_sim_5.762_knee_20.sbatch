#!/bin/bash
#SBATCH --job-name=fl_20261203-052732_125768_sim_5.762_knee_20
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/jobs/20261203-052732_125768_sim_5.762_knee_20.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0009_sim.py --manifest /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/design/manifest.json --budget 5.762 --cond knee --delta 20 --reps 100 --B 500 --procs 4 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/sim/sim_5.762_knee_20.json'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
