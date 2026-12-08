#!/bin/bash
#SBATCH --job-name=fl_20261203-035926_230e57_design
#SBATCH --output=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/jobs/20261203-035926_230e57_design.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /home1/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /home1/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0009_design.py --out /home1/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/design'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
