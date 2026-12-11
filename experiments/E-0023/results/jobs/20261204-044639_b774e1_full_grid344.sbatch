#!/bin/bash
#SBATCH --job-name=aqrl_20261204-044639_b774e1_full_grid344
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/jobs/20261204-044639_b774e1_full_grid344.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=A100-80GB
#SBATCH --qos=add_hpgpu
#SBATCH --exclude=n65,n84,n49,n80,n60
#SBATCH --cpus-per-task=4
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs /NAS/SJ/actquant/rloop/experiments/E-0023/results/prep/cfg_grid344.json --panel ../rloop/experiments/E-0013/results/panel/panel_items.jsonl --m 100 --out /NAS/SJ/actquant/rloop/experiments/E-0023/results/runs/grid344'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
