#!/bin/bash
# E-0128 p9 (b) worker (gs15, inside aqrl_main). usage: p9units.sh <gpu> ; claims shards p9/shards/s*.txt (one tag per line) by mkdir p9/claims/<s>.
G=$1; X=/SSD/actquant_rloop/E-0128; source $X/code/env128g.sh; cd $X || exit 1; mkdir -p p9/claims p9/cells logs; export CUDA_VISIBLE_DEVICES=$G
for S in $(ls p9/shards | sed 's/.txt//'); do
  mkdir p9/claims/$S 2>/dev/null || continue
  s=$(date +%s); RID=E-0128-p9u-$S; echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  CELLS=$(sed 's#.*#PLAN=p9/urun=&:1000#' p9/shards/$S.txt | paste -sd,)
  export TRITON_CACHE_DIR=/tmp/triton128p9_$G
  python -u code/strided128_p8.py --traces p6/traces118p6.json --teacher-file p8/teacher_orig.pt --sub sub40.json --strides 128 --keep --out p9/cells --cells "$CELLS" > logs/$RID.log 2>&1; rc=$?
  echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $X/jobs_gs15.jsonl
  rm -rf /tmp/triton128p9_$G
  if [ $rc -ne 0 ]; then rmdir p9/claims/$S; exit 1; fi
done
