#!/bin/bash
#SBATCH --job-name=fl_20261203-062017_d13a25_gate_verify
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0016/results/jobs/20261203-062017_d13a25_gate_verify.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10,cpu-max16,cpu-max24
#SBATCH --qos=nogpu
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
python3 -u experiments/E-0016/code/verify_gate.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0016
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
