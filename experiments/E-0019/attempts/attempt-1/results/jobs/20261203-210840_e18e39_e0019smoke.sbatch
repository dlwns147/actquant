#!/bin/bash
#SBATCH --job-name=fl_20261203-210840_e18e39_e0019smoke
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0019/results/jobs/20261203-210840_e18e39_e0019smoke.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=L40S
#SBATCH --qos=normal
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0019_probe.py --docset heldout --arms fp16,knap:5.155 --ndoc 1 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0019/results/smoke --freeze /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0019/results/frozen_docs.json'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
