#!/bin/bash
# E-0132 p6 worker (gs15 aqrl_main). usage: p6.sh <gpu> <queue>. queue lines "ARM SEED"; ARM in BF16FP BF16S30 K3FP K3S30 (KV bf16=--kv NONE | K3; state fp32 | S30), uncapped (--mb 0, no eviction), fresh120 items, cap 16384 (env CAP/NARG/OUT for smoke).
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0132; cd $X || exit 1; OUT=${OUT:-acc6}; mkdir -p claims6 logs6 $OUT; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 20; done; return 0; }
while read ARM K; do
  TAG=${ARM}_unc_k$K; [ -e claims6/$OUT.$TAG ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims6/$OUT.$TAG 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0132-p6-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs6_gs15.jsonl
  ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton132p6_${G}
    export E132_LS=0; KV=K3; EXTRA=(--state fp32); ST=fp32
    case $ARM in BF16FP) KV=NONE;; BF16S30) KV=NONE; ST=S30;; K3S30) ST=S30;; esac
    if [ $ST != fp32 ]; then export E125_FQ=1; EXTRA=(--state $ST --s32 /SSD/actquant_rloop/E-0121/plans/plan_$ST.pt); export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1; fi
    python -u $X/code/run125.py --kv $KV "${EXTRA[@]}" --mb 0 --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items items/fresh120.json --k $K --cap ${CAP:-16384} --max-seqs 128 --util 0.85 ${NARG} --out $OUT --tag $TAG > logs6/p6_${OUT}_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0128/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs6/p6_${OUT}_${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0132-p6-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs6_gs15.jsonl
  rm -rf /tmp/triton132p6_${G}
done < $Q
