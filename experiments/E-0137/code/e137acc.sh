#!/bin/bash
# E-0137 worker (copy of E-0128 p12acc.sh, mode J only). usage: e137acc.sh <gpu> <TAG> [<TAG>...]; jobs file $JOBS (default /SSD/actquant_rloop/E-0137/accjobs.txt): TAG|MODE|args|seeds|items.json
# launch_4 issue 2: run131.py runs through idwrap131.py (per-row worker input-id hash + checkpoint content digest; sidecar $OUTD/<TAG>_ident.json). Out dir $OUTD (default acc137) under E-0132 cwd: <TAG>_pm.jsonl + pu_<TAG>.jsonl; cap $CAPV (default 16384), --mb 0. Refuses to start if the GPU has >= 300 MiB used.
G=$1; shift; X=/SSD/actquant_rloop/E-0132; R=/SSD/actquant_rloop/E-0128; E=/SSD/actquant_rloop/E-0137; cd $X || exit 1; OUT=${OUTD:-acc137}; JF=${JOBS:-$E/accjobs.txt}; mkdir -p claims137 logs137 $OUT; export CUDA_VISIBLE_DEVICES=$G
for TAG in "$@"; do
  U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 300 ] || { echo "GPU $G busy ($U MiB)"; exit 3; }
  mkdir claims137/$OUT.$TAG 2>/dev/null || continue
  IFS='|' read T MODE ARGS KS ITEMS < <(grep "^$TAG|" $JF)
  s=$(date +%s); echo "{\"run_id\": \"E-0137-acc-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $E/jobs137_gs15.jsonl
  ( source $R/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton137_${G}
    export E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E132_LS=0
    COMMON=(--mb 0 --res $R/code125/reservation.json --items items/$ITEMS --k $KS --cap ${CAPV:-16384} --max-seqs 128 --util 0.85 --out $OUT --tag $TAG)
    set -- $ARGS
    CMD=(python -u $E/code/idwrap131.py $X/code/run131.py --kv $1 --state $2 --s32 $3 --state-bytes $4 "${COMMON[@]}")
    "${CMD[@]}" > logs137/acc_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source $R/code125/env128as.sh; python $R/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs137/acc_${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0137-acc-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $E/jobs137_gs15.jsonl
  rm -rf /tmp/triton137_${G}; if [ $rc -ne 0 ]; then rmdir claims137/$OUT.$TAG; exit 1; fi
done
