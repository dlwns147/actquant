#!/bin/bash
#SBATCH --job-name=aqrl_20261203-212918_61f30f_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/jobs/20261203-212918_61f30f_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0013_sample.py draw /NAS/SJ/actquant/rloop/experiments/E-0013/results/draws --seed 9001 --budget 5.155 --n 1 --tag pilot_5.155 && python3 -u tests/rloop/e0013_sample.py draw /NAS/SJ/actquant/rloop/experiments/E-0013/results/draws --seed 9001 --budget 5.762 --n 1 --tag pilot_5.762 && python3 -u tests/rloop/e0013_mkcfgs.py /NAS/SJ/actquant/rloop/experiments/E-0013/results/draws/cfgs_pilot4.json knap:7 knap:13 /NAS/SJ/actquant/rloop/experiments/E-0013/results/draws/draws_pilot_5.155.json /NAS/SJ/actquant/rloop/experiments/E-0013/results/draws/draws_pilot_5.762.json'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
