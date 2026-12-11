#!/bin/bash
#SBATCH --job-name=aqrl_20261204-145026_82c09e_t19_dense_2_3
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0035/results/jobs/20261204-145026_82c09e_t19_dense_2_3.log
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
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'set -o pipefail && pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -B -u tests/rloop/t19_gap.py --phase dense --allocs 2,3 --out /NAS/SJ/actquant/rloop/experiments/E-0035/results/raw'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
