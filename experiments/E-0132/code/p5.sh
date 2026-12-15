#!/bin/bash
# E-0132 p5 worker (gs15 aqrl_main). usage: p5.sh <gpu> <queue>. queue lines "ARM MB"; ARM in S20 S30 fp32 ALL16; K3 KV; ZebraLogic fresh120 (p5/fresh_zebra120.json), seeds k 0,1 in one job, cap 16384 (env CAP/NARG/OUT/KS override for smoke).
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0132; cd $X || exit 1; OUT=${OUT:-acc5}; mkdir -p claims5 logs5 $OUT; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 20; done; return 0; }
while read ARM MB; do
  TAG=K3-${ARM}_m${MB}; [ -e claims5/$OUT.$TAG ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims5/$OUT.$TAG 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0132-p5-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs5_gs15.jsonl
  ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton132p5_${G}
    export E132_LS=0; EXTRA=(--state fp32); ST=$ARM
    if [ $ST != fp32 ]; then export E125_FQ=1; EXTRA=(--state $ST --s32 /SSD/actquant_rloop/E-0121/plans/plan_$ST.pt); export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1; fi
    python -u $X/code/run125.py --kv K3 "${EXTRA[@]}" --mb $MB --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items p5/fresh_zebra120.json --k ${KS:-0,1} --cap ${CAP:-16384} --max-seqs 128 --util 0.85 ${NARG} --out $OUT --tag $TAG > logs5/p5_${OUT}_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    python $X/code/score_p5.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl >> logs5/p5_${OUT}_${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0132-p5-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs5_gs15.jsonl
  rm -rf /tmp/triton132p5_${G}
done < $Q
