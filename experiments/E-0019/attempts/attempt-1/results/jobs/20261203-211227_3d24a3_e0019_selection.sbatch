#!/bin/bash
#SBATCH --job-name=fl_20261203-211227_3d24a3_e0019_selection
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0019/results/jobs/20261203-211227_3d24a3_e0019_selection.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=L40S
#SBATCH --qos=normal
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0019_probe.py --docset selection --arms fp16,knap:4.548,s0le:4.548,knap:5.155,s0le:5.155,knap:5.357,s0le:5.357,knap:5.762,s0le:5.762 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0019/results/raw --freeze /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0019/results/frozen_docs.json'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
