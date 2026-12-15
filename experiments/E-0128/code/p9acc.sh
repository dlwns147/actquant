#!/bin/bash
# E-0128 p9 (c) accuracy worker (gs15 aqrl_main). usage: p9acc.sh <gpu> <DIR/TAG:KS> ...   DIR = p8/run (static plan, runs.json) or p9/sch (schedule json + kv_/plan_ files); KS = seeds k (comma).
# fresh120 (E-0132 items/fresh120.json), NO cap (--mb 0), cap 16384 tokens, E125_FQ=1 E125_FUSED=0 (schedule needs the unfused decode path), run129.py (= run125 + --sched). Output E-0132/acc9/<TAG>_pm.jsonl (resumes per (item, k)).
G=$1; shift; X=/SSD/actquant_rloop/E-0132; R=/SSD/actquant_rloop/E-0128; cd $X || exit 1; OUT=acc9; mkdir -p claims9 logs9 $OUT; export CUDA_VISIBLE_DEVICES=$G
for ENT in "$@"; do
  DT=${ENT%%:*}; KS=${ENT##*:}; D=$R/${DT%/*}/; D=$R/$(dirname $DT); TAG=$(basename $DT)
  mkdir claims9/${TAG}_${KS//,/} 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p9acc-${TAG}-k${KS//,/}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs9_gs15.jsonl
  ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton128p9a_${G}
    export E125_FQ=1 E125_FUSED=0 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E132_LS=0
    if [ $(dirname $DT) = p9/sch ]; then
      EXTRA=(--state JSCH --s32 $D/plan_$TAG.pt --state-bytes 1 --sched $D/$TAG.json --kvplan $D/kv_$TAG.json)
    else
      read ST SB S32 < <(python3 -c "
import json;r=json.load(open('$D/runs.json'))['$TAG'];print(r['state'], r['state_bytes'] or 0, r['s32'] or '-')")
      if [ $ST = fp32 ]; then EXTRA=(--state fp32 --kvplan $D/kv_$TAG.json); else EXTRA=(--state $ST --s32 $D/$S32 --state-bytes $SB --kvplan $D/kv_$TAG.json); fi
    fi
    python -u $X/code/run129.py --kv MIX "${EXTRA[@]}" --mb 0 --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items items/fresh120.json --k $KS --cap 16384 --max-seqs 128 --util 0.85 --out $OUT --tag $TAG ${N:+--n $N} > logs9/p9acc_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0128/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs9/p9acc_${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0128-p9acc-${TAG}-k${KS//,/}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs9_gs15.jsonl
  rm -rf /tmp/triton128p9a_${G}
done
