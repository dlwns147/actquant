#!/bin/bash
#SBATCH --job-name=aqrl_20261203-212918_9ce6bf_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/jobs/20261203-212918_9ce6bf_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpu-max10
#SBATCH --qos=nogpu
#SBATCH --mem=32G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'python3 -u tests/rloop/e0013_prep.py /NAS/SJ/actquant/rloop/experiments/E-0013/results/fresh/fresh_keys.json /NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/part_kilt_hotpotqa --max_m 100 --tasks kilt_hotpotqa'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
