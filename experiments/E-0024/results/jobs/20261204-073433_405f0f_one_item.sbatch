#!/bin/bash
#SBATCH --job-name=aqrl_20261204-073433_405f0f_one_item
#SBATCH --output=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0024/results/jobs/20261204-073433_405f0f_one_item.log
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
cd /login2-data/leesangjun/SJ/actquant/rloop
echo "RLOOP_PROVENANCE host=$(hostname) cuda_visible=${CUDA_VISIBLE_DEVICES:-all} gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+, " | paste -sd";" -)"
echo "__RLOOP_T0 $(date +%s)"
bash -lc 'timeout 900 python3 -c '"'"'import json; p="/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/analysis/summary.json"; r=json.load(open(p))["tasks"][0]; assert r["n_pairs"]==100 and 0<=r["paired_sd"]<=2; print(json.dumps({k:r[k] for k in ("budget","task","n_pairs","paired_sd")}))'"'"''
rc=$?
echo "__RLOOP_T1 $(date +%s)"
exit $rc
