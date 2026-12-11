#!/bin/bash
#SBATCH --job-name=aqrl_20261204-185129_630ae8_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0038/results/jobs/20261204-185129_630ae8_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=A100-80GB
#SBATCH --qos=add_hpgpu
#SBATCH --exclude=n65,n84,n49,n80,n60
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0013_score2.py --cfgs /NAS/SJ/actquant/rloop/experiments/E-0038/results/lock/cfg_0.json --panel /NAS/SJ/actquant/rloop/experiments/E-0038/results/panel/panel_items.jsonl --m 221 --tasks kilt_triviaqa --out /NAS/SJ/actquant/rloop/experiments/E-0038/results/verdict/kilt_triviaqa'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
