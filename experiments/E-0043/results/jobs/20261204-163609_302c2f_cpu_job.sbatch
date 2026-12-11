#!/bin/bash
#SBATCH --job-name=aqrl_20261204-163609_302c2f_cpu_job
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0043/results/jobs/20261204-163609_302c2f_cpu_job.log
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
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0043_judge.py --arm pool:0 --split judge --start 0 --n 1 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0043/results/smoke/pool0.jsonl && python3 -u tests/rloop/e0043_judge.py --arm fp16_aligned --split judge --start 0 --n 1 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0043/results/smoke/fp16_aligned.jsonl && python3 -u tests/rloop/e0043_screen.py --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0043/results/stage1 && python3 -u tests/rloop/e0043_judge.py --arm sanity_v2 --pairs /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0043/results/stage1/pairs.json --split calibration --start 100 --n 100 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0043/results/rows/sanity_v2.jsonl && python3 -u tests/rloop/e0043_judge.py --arm sanity_v8 --pairs /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0043/results/stage1/pairs.json --split calibration --start 100 --n 100 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0043/results/rows/sanity_v8.jsonl'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
