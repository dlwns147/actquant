#!/bin/bash
#SBATCH --job-name=fl_20261202-195308_faa54e_e1auditsmoke2
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results/jobs/20261202-195308_faa54e_e1auditsmoke2.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0001_audit.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0001/results --smoke --R 200'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
