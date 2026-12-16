#!/bin/bash
# E-0128 p32 step 1 worker (gs15 aqrl_main). usage: p32jsd.sh <gpu> <w16|w4> <strides> <tag,tag,...> : student, sub32 cost traces, bf16 teacher, whole-plan JSD at the given strides.
G=$1; ST=$2; STR=$3; TAGS=$4; X=/SSD/actquant_rloop/E-0128; MD=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; [ "$ST" = w4 ] && MD=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
source $X/code/env128g.sh; cd $X || exit 1; export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/tmp/triton32_$G; mkdir -p logs p32
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo "GPU $G busy"; exit 3; }
CELLS=$(echo $TAGS | tr ',' '\n' | sed 's#.*#PLAN=p32/addr=&:1000#' | paste -sd,)
RID=E-0128-p32jsd-$ST-g$G-s${STR//,/_}
python -u code/strided128_p8.py --traces p6/traces118p6.json --teacher-file p24/teacher_bf16_120.pt --model $MD --sub sub32.json --strides $STR --keep --out p32/jsd_$ST --cells "$CELLS" > logs/$RID.log 2>&1; rc=$?
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc}" >> $X/jobs_gs15.jsonl
