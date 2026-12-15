#!/bin/bash
# E-0128 p8 step 4 worker (gs15 aqrl_main). usage: p8acc.sh <gpu> <tag> [<tag> ...]   tags of /SSD/actquant_rloop/E-0128/p8/run/runs.json.
# plan KV (MIX, per-unit W) + state plan, NO cap (--mb 0 -> no eviction), fresh120 items (E-0132 items/fresh120.json), seed 0, cap 16384 tokens. Same env as E-0132 p3.sh.
G=$1; shift; X=/SSD/actquant_rloop/E-0132; P=/SSD/actquant_rloop/E-0128/p8/run; cd $X || exit 1; OUT=acc8; mkdir -p claims8 logs8 $OUT; export CUDA_VISIBLE_DEVICES=$G
for TAG in "$@"; do
  mkdir claims8/$TAG 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p8acc-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs8_gs15.jsonl
  ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton128p8_${G}
    read ST SB S32 < <(python3 -c "
import json;r=json.load(open('$P/runs.json'))['$TAG'];print(r['state'], r['state_bytes'] or 0, r['s32'] or '-')")
    EXTRA=(--state $ST); if [ $ST = fp32 ]; then EXTRA=(--state fp32); else export E125_FQ=1; EXTRA=(--state $ST --s32 $P/$S32 --state-bytes $SB); export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1; fi
    export E132_LS=0
    python -u $X/code/run125.py --kv MIX --kvplan $P/kv_$TAG.json "${EXTRA[@]}" --mb 0 --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items items/fresh120.json --k 0 --cap 16384 --max-seqs 128 --util 0.85 --out $OUT --tag $TAG > logs8/p8acc_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0128/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs8/p8acc_${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0128-p8acc-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs8_gs15.jsonl
  rm -rf /tmp/triton128p8_${G}
done
