#!/bin/bash
# E-0128 p6 worker (gs15 aqrl_main). usage: p6.sh <gpu> <queue>. queue lines "ARM MB SEED"; ARM in ADA S20 S30 fp32 ALL16. Fresh120 items (E-0132), cap 16384, E-0132 run125 fast path.
# ADA = front-lookup pick (plans in p6r/picks via mkrun128.py; kv MIX + GGA state plan), others as E-0132 p3/p4. Claims in p6r/claims; GPU must be free (<1500 MiB) before each job.
G=$1; Q=$2; B=/SSD/actquant_rloop; X=$B/E-0128/p6r; W=$B/E-0132; cd $X || exit 1; OUT=acc; mkdir -p claims logs $OUT; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 20; done; return 0; }
while read ARM MB K; do
  TAG=${ARM}_m${MB}_k$K; [ -e claims/$TAG ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims/$TAG 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p6-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs6_gs15.jsonl
  ( source $B/E-0128/code125/env128a.sh; export PYTHONPATH=$W/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton128p6_${G}
    export E132_LS=0; KV=K3; EXTRA=(--state fp32); ST=fp32
    case $ARM in S20) ST=S20;; S30) ST=S30;; ALL16) ST=ALL16;; esac
    if [ $ARM = ADA ]; then
      PT=$(python3 -c "import json;print(json.load(open('picks/runs.json'))['M$MB']['state_bytes'])")
      KVA=(--kv MIX --kvplan picks/kv_M$MB.json); EXTRA=(--state JM$MB --s32 picks/plan_M$MB.pt --state-bytes $PT)
    else KVA=(--kv $KV); if [ $ST != fp32 ]; then EXTRA=(--state $ST --s32 $B/E-0121/plans/plan_$ST.pt); fi; fi
    if [ $ARM = ADA ] || [ $ST != fp32 ]; then export E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1; fi
    python -u $W/code/run125.py "${KVA[@]}" "${EXTRA[@]}" --mb $MB --res $B/E-0128/code125/reservation.json --items $W/items/fresh120.json --k $K --cap ${CAP:-16384} --max-seqs 128 --util 0.85 ${NARG} --out $OUT --tag $TAG > logs/${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source $B/E-0128/code125/env128as.sh; python $B/E-0128/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs/${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0128-p6-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs6_gs15.jsonl
  rm -rf /tmp/triton128p6_${G}
done < $Q
