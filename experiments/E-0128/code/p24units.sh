#!/bin/bash
# E-0128 p24 worker: p9 unit sweep on 120 traces. usage: p24units.sh <gpu>; claims p9/shards/*.txt via p24/claims_w16
G=$1; X=/SSD/actquant_rloop/E-0128; source $X/code/env128g.sh; cd $X || exit 1; mkdir -p p24/claims_w16 p24/cells_w16 logs; export CUDA_VISIBLE_DEVICES=$G
for S in $(ls p9/shards | sed s/.txt//); do
  mkdir p24/claims_w16/$S 2>/dev/null || continue
  s=$(date +%s); RID=E-0128-p24w16u-$S; echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  CELLS=$(sed s#.*#PLAN=p9/urun=\&:1000# p9/shards/$S.txt | paste -sd,)
  export TRITON_CACHE_DIR=/tmp/triton24_$G
  python -u code/strided128_p8.py --traces p6/traces118p6.json --teacher-file p24/teacher_bf16_120.pt --model /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B --strides 128 --keep --out p24/cells_w16 --cells "$CELLS" > logs/$RID.log 2>&1; rc=$?
  echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $X/jobs_gs15.jsonl
  rm -rf /tmp/triton24_$G
  if [ $rc -ne 0 ]; then rmdir p24/claims_w16/$S; exit 1; fi
done
