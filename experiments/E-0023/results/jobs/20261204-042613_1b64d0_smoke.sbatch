#!/bin/bash
#SBATCH --job-name=aqrl_20261204-042613_1b64d0_smoke
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/jobs/20261204-042613_1b64d0_smoke.log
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
bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && cp /NAS/SJ/actquant/rloop/experiments/E-0023/results/prep/cfg_grid344.json /tmp/t12_grid_smoke.json && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs /tmp/t12_grid_smoke.json --panel ../rloop/experiments/E-0013/results/panel/panel_items.jsonl --tasks json_kv --m 1 --out /tmp/t12_grid_smoke_out && mkdir -p /NAS/SJ/actquant/rloop/experiments/E-0023/results/smoke && cp -r /tmp/t12_grid_smoke_out/. /NAS/SJ/actquant/rloop/experiments/E-0023/results/smoke/ && rm -rf /tmp/t12_grid_smoke_out /tmp/t12_grid_smoke.json'
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
