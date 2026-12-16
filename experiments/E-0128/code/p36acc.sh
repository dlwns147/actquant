#!/bin/bash
# E-0128 p36 accuracy worker (p12acc.sh + MODE G: MIX kvplan + fp32 state, no FQ) (gs15 aqrl_main). usage: p36acc.sh <gpu> <TAG> [<TAG>...]; jobs in /SSD/actquant_rloop/E-0128/p12/accjobs.txt: TAG|MODE|args|seeds
# MODE J: "KV state s32 state_bytes T" (KV PK / PK432 with explicit thresholds T, or static K3; fq125 state), MODE M: "kvplan.json state s32 state_bytes" (static joint K/V per layer), MODE F: "KV" (KIVI g128 static uniform + fp32 state)
# fresh120 (E-0132 items/fresh120.json), --mb 0, cap 16384. Out E-0132/acc12/<TAG>_pm.jsonl + pu_<TAG>.jsonl. Refuses to start if the GPU has >= 300 MiB used.
G=$1; shift; X=/SSD/actquant_rloop/E-0132; R=/SSD/actquant_rloop/E-0128; cd $X || exit 1; OUT=acc12; mkdir -p claims36 logs36 $OUT; export CUDA_VISIBLE_DEVICES=$G
for TAG in "$@"; do
  U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 300 ] || { echo "GPU $G busy ($U MiB)"; exit 3; }
  mkdir claims36/$TAG 2>/dev/null || continue
  IFS='|' read T MODE ARGS KS < <(grep "^$TAG|" $R/p36/accjobs.txt)
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p36acc-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs36_gs15.jsonl
  ( source $R/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton128p12a_${G}
    export E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1 E132_LS=0
    COMMON=(--mb 0 --res $R/code125/reservation.json --items items/${ITEMS:-fresh120_p12.json} --k $KS --cap 16384 --max-seqs 128 --util 0.85 --out $OUT --tag $TAG)
    set -- $ARGS
    case $MODE in
      J) EX=(); [ "$5" != "-" ] && EX=(--T $5); CMD=(python -u $X/code/run131.py --kv $1 --state $2 --s32 $3 --state-bytes $4 "${EX[@]}" "${COMMON[@]}");;
      M) CMD=(python -u $X/code/run131.py --kv MIX --kvplan $1 --state $2 --s32 $3 --state-bytes $4 "${COMMON[@]}");;
      G) export E125_FQ=0; CMD=(python -u $X/code/run131.py --kv MIX --kvplan $1 --state fp32 "${COMMON[@]}");;
      F) export E125_FQ=0; CMD=(python -u $X/code/run131.py --kv $1 --state fp32 "${COMMON[@]}");;
    esac
    "${CMD[@]}" > logs36/p36acc_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source $R/code125/env128as.sh; python $R/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs36/p36acc_${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0128-p36acc-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs36_gs15.jsonl
  rm -rf /tmp/triton128p12a_${G}; [ $rc -ne 0 ] && { rmdir claims36/$TAG; exit 1; }
done
