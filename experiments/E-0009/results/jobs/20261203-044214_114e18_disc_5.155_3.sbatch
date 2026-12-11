#!/bin/bash
#SBATCH --job-name=fl_20261203-044214_114e18_disc_5.155_3
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/jobs/20261203-044214_114e18_disc_5.155_3.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0009_probe.py --manifest /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/design/manifest.json --split disc --names b5.155_disc_12,b5.155_disc_13,b5.155_disc_14,b5.155_disc_15 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/disc/disc_5.155_3.jsonl'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
