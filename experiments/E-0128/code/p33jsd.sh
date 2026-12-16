#!/bin/bash
# E-0128 p33 step 2 worker (copy of p29jsd.sh) (gs15 aqrl_main). usage: p33jsd.sh <gpu> <strides> <tag,tag,...> : W16 student, sub40 cost traces, bf16 teacher, whole-plan JSD at the given strides.
G=$1; ST=$2; TAGS=$3; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
source $X/code/env128g.sh; cd $X || exit 1; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton33_$G; mkdir -p logs p33
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
CELLS=$(echo $TAGS | tr ',' '\n' | sed 's#.*#PLAN=p33/addr=&:1000#' | paste -sd,)
RID=E-0128-p33jsd-g$G-s${ST//,/_}; s=$(date +%s); echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"launch\", \"status\": \"running\", \"eta\": \"$(date -d '+50 min' +%FT%H:%M)\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
python -u code/strided128_p8.py --traces p6/traces118p6.json --teacher-file p24/teacher_bf16_120.pt --model $W16 --sub sub40.json --strides $ST --keep --out p33/jsd --cells "$CELLS" > logs/$RID.log 2>&1; rc=$?
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"status\": \"done\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc}" >> $X/jobs_gs15.jsonl
