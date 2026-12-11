#!/bin/bash
#SBATCH --job-name=fl_20261203-040023_0429f4_smoke
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/jobs/20261203-040023_0429f4_smoke.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0009_probe.py --manifest /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/design/manifest.json --split disc --names fp16,b5.155_disc_00 --repeat 2 --n_ep 1 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0009/results/smoke/smoke.jsonl'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
