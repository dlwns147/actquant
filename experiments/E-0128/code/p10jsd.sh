#!/bin/bash
# E-0128 p10 JSD worker (gs15, inside aqrl_main). usage: p10jsd.sh <gpu> <shard>  ; shard file p10/shards/<shard>.txt = comma-separated cells (strided130 --cells syntax)
G=$1; S=$2; X=/SSD/actquant_rloop/E-0128; source $X/code/env128g.sh; cd $X || exit 1; mkdir -p p10/cells logs; export CUDA_VISIBLE_DEVICES=$G
RID=E-0128-p10-$S; s=$(date +%s); echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
export TRITON_CACHE_DIR=/tmp/triton128p10_$G
python -u code/strided130.py --traces p6/traces118p6.json --teacher-file p8/teacher_orig.pt --sub sub40.json --strides 128 --keep --out p10/cells --cells "$(cat p10/shards/$S.txt)" > logs/$RID.log 2>&1; rc=$?
echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $X/jobs_gs15.jsonl
rm -rf /tmp/triton128p10_$G; exit $rc
