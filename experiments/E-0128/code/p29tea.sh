#!/bin/bash
# E-0128 p29 step 5: teacher (bf16 W16 A0) dumps on the student generations. usage: p29tea.sh <gpu> <trace tag>...   e.g. G29_DG82_k0
G=$1; shift; X=/SSD/actquant_rloop/E-0128; E2=/SSD/actquant_rloop/E-0132; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
source $X/code/env128g.sh; cd $X || exit 1; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton29t_$G
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
for T in "$@"; do
  RID=E-0128-p29tea-$T; echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $(date +%s), \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  python -u code/strided128_p8.py --traces p29/gen/traces_$T.json --items $E2/items/p26_math30.json --cells A0:0 --model $W16 --dump-teacher p29/gen/teacher_$T.pt --strides 128 --out p29/gen/tmp_$T > logs/$RID.log 2>&1; rc=$?
  echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc}" >> $X/jobs_gs15.jsonl
  [ $rc -eq 0 ] || exit 1
done
