#!/bin/bash
#SBATCH --job-name=fl_20261203-045142_51ad02_cpu_job
#SBATCH --output=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0012/results/jobs/20261203-045142_51ad02_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /home1/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /home1/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0012_shuffle.py --manifest_only --out /home1/leesangjun/SJ/actquant/rloop/experiments/E-0012/results/manifest.json && python3 -u tests/rloop/e0012_shuffle.py --arm knap:5.155 --smoke --out /home1/leesangjun/SJ/actquant/rloop/experiments/E-0012/results/smoke2/knap_5.155.jsonl'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
