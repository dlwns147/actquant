#!/bin/bash
# E-0132 p4 worker (gs15 aqrl_main). usage: p4.sh <gpu> <queue>. queue lines "ARM MB SEED"; ARM in PK ALL16. PK = progressive KV + fp32 state; ALL16 = K3 KV + ALL16 plan (fp16 state + PW); fresh120 items, cap 16384 (env CAP/NARG/OUT override for smoke).
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0132; cd $X || exit 1; OUT=${OUT:-acc4}; mkdir -p claims4 logs4 $OUT; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 20; done; return 0; }
while read ARM MB K; do
  if [ $ARM = PK ]; then TAG=PK-fp32_m${MB}_k$K; else TAG=K3-${ARM}_m${MB}_k$K; fi; [ -e claims4/$OUT.$TAG ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims4/$OUT.$TAG 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0132-p4-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs4_gs15.jsonl
  ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton132p4_${G}
    export E132_LS=0; KV=K3; EXTRA=(--state fp32); ST=fp32
    case $ARM in PK) KV=PK;; ALL16) ST=ALL16;; esac
    if [ $ST != fp32 ]; then export E125_FQ=1; EXTRA=(--state $ST --s32 /SSD/actquant_rloop/E-0121/plans/plan_$ST.pt); export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1; fi
    python -u $X/code/run125.py --kv $KV "${EXTRA[@]}" --mb $MB --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items items/fresh120.json --k $K --cap ${CAP:-16384} --max-seqs 128 --util 0.85 ${NARG} --out $OUT --tag $TAG > logs4/p4_${OUT}_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0128/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs4/p4_${OUT}_${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0132-p4-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs4_gs15.jsonl
  rm -rf /tmp/triton132p4_${G}
done < $Q
