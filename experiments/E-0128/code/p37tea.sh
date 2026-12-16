#!/bin/bash
# E-0128 p37 B2: teacher (bf16 W16 A0) dumps on the p27 student generations. usage: p37tea.sh <gpu> <tag>...  e.g. P37_DG82_k0
G=$1; shift; X=/SSD/actquant_rloop/E-0128; E2=/SSD/actquant_rloop/E-0132; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
source $X/code/env128g.sh; cd $X || exit 1; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton37t_$G
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
for T in "$@"; do
  RID=E-0128-p37tea-$T; echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"launch\", \"status\": \"running\", \"t\": $(date +%s), \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  python -u code/strided128_p8.py --traces p37/gen/traces_$T.json --items $E2/items/fresh120_p12.json --cells A0:0 --model $W16 --dump-teacher p37/gen/teacher_$T.pt --strides 128 --out p37/gen/tmp_$T > logs/$RID.log 2>&1; rc=$?
  echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc}" >> $X/jobs_gs15.jsonl
  [ $rc -eq 0 ] || exit 1
done
