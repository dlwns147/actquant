#!/bin/bash
# E-0128 p37 tests C/D worker (gs15 aqrl_main). usage: p37run.sh <gpu> <w16|w4> <strides> <tag,tag,...>: student, sub40 W4 traces, bf16 teacher, K3 KV + state plan from p37/addr; npz has jsd, nll, top1, lpt1.
G=$1; ST=$2; STR=$3; TAGS=$4; X=/SSD/actquant_rloop/E-0128; MD=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; [ "$ST" = w4 ] && MD=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
source $X/code/env128g.sh; cd $X || exit 1; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton37_$G; mkdir -p logs p37
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
CELLS=$(echo $TAGS | tr ',' '\n' | sed 's#.*#PLAN=p37/addr=&:1000#' | paste -sd,)
RID=E-0128-p37jsd-$ST-g$G-s${STR//,/_}; echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"launch\", \"status\": \"running\", \"t\": $(date +%s), \"gpu\": $G, \"eta\": \"$(date -d '+40 min' +%FT%H:%M)\"}" >> $X/jobs_gs15.jsonl
python -u code/strided128_p37.py --traces p6/traces118p6.json --teacher-file p24/teacher_bf16_120.pt --model $MD --sub sub40.json --strides $STR --keep --out p37/jsd_$ST --cells "$CELLS" > logs/$RID.log 2>&1; rc=$?
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc}" >> $X/jobs_gs15.jsonl
