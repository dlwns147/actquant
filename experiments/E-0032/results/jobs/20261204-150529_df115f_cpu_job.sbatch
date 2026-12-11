#!/bin/bash
#SBATCH --job-name=aqrl_20261204-150529_df115f_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0032/results/jobs/20261204-150529_df115f_cpu_job.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t17_passage_order.py --arm selm_prbf --budget 5.762 --dir save/awq_table/2611250200_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_selm_prbf --idx 6 --start 0 --end 128 --seed 95 --out experiments/E-0032/results/full'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
