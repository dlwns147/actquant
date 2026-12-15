#!/bin/bash
# E-0128 p10 accuracy worker (gs15 aqrl_main). usage: p10acc.sh <gpu> <TAG> [<TAG> ...] ; job lines in /SSD/actquant_rloop/E-0128/p10/accjobs.txt: TAG|MODE|args|seeds
# MODE J: "tmb state s32file state_bytes"  (PK progressive KV, threshold cap tmb MB, NO eviction, state plan file via fq125)   MODE P8: "tag" (p8/run plan, MIX KV)   MODE P9S: "dir/tag" (p9 static schedule json, run129 sched path, FUSED=0)
# fresh120 (E-0132 items/fresh120.json), --mb 0 (no cap / eviction), cap 16384 tokens. Out E-0132/acc10/<TAG>_pm.jsonl + pu_<TAG>.jsonl (score121).
G=$1; shift; X=/SSD/actquant_rloop/E-0132; R=/SSD/actquant_rloop/E-0128; cd $X || exit 1; OUT=acc10; mkdir -p claims10 logs10 $OUT; export CUDA_VISIBLE_DEVICES=$G
for TAG in "$@"; do
  mkdir claims10/$TAG 2>/dev/null || continue
  IFS='|' read T MODE ARGS KS < <(grep "^$TAG|" $R/p10/accjobs.txt)
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p10acc-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs10_gs15.jsonl
  ( source $R/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton128p10a_${G}
    export E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E132_LS=0
    COMMON=(--mb 0 --res $R/code125/reservation.json --items items/fresh120.json --k $KS --cap 16384 --max-seqs 128 --util 0.85 --out $OUT --tag $TAG)
    case $MODE in
      J) set -- $ARGS; CMD=(python -u $X/code/run130.py --kv PK --tmb $1 --state $2 --s32 $3 --state-bytes $4 "${COMMON[@]}");;
      P8) P=$R/p8/run; read ST SB S32 < <(python3 -c "
import json;r=json.load(open('$P/runs.json'))['$ARGS'];print(r['state'], r['state_bytes'] or 0, r['s32'] or '-')")
          if [ $ST = fp32 ]; then export E125_FQ=0; EX=(--state fp32 --kvplan $P/kv_$ARGS.json); else EX=(--state $ST --s32 $P/$S32 --state-bytes $SB --kvplan $P/kv_$ARGS.json); fi
          CMD=(python -u $X/code/run130.py --kv MIX "${EX[@]}" "${COMMON[@]}");;
      P9S) D=$R/$(dirname $ARGS); B=$(basename $ARGS); export E125_FUSED=0
          CMD=(python -u $X/code/run129.py --kv MIX --state JSCH --s32 $D/plan_$B.pt --state-bytes 1 --sched $D/$B.json --kvplan $D/kv_$B.json "${COMMON[@]}");;
    esac
    "${CMD[@]}" > logs10/p10acc_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source $R/code125/env128as.sh; python $R/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs10/p10acc_${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0128-p10acc-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs10_gs15.jsonl
  rm -rf /tmp/triton128p10a_${G}; [ $rc -ne 0 ] && { rmdir claims10/$TAG; exit 1; }
done
