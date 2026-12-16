#!/bin/bash
# E-0128 p32: G2 capture (gs15 aqrl_main). usage: p32g2.sh <gpu>
G=$1; X=/SSD/actquant_rloop/E-0128; source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; cd $X || exit 1; mkdir -p p32 logs
export CUDA_VISIBLE_DEVICES=$G; U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
M=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; s=$(date +%s)
python -u code/p32_g2.py --model $M --out p32/g2.pt > logs/p32g2.log 2>&1; rc=$?
echo "{\"run_id\": \"E-0128-p32g2\", \"exp\": \"E-0128\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc}" >> $X/jobs_gs15.jsonl
