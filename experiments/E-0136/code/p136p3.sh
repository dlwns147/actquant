#!/bin/bash
# E-0136 p3 accuracy worker: queue lines "ARM K PLAN PB BENCH(math|zebra)"; fresh120b MATH / E-0132 p5 fresh zebra120; claims_p3/
# usage: p136.sh <gpu> <queue>; queue lines "TAG SEED PLANFILE PLANBYTES"
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0136; cd $X || exit 1; OUT=${OUT:-acc3}; mkdir -p claims3 claims logs $OUT; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 20; done; return 0; }
while read ARM K PLAN PB BN; do
  TAG=${BN}_${ARM}_unc_k$K; [ -e claims3/$OUT.$TAG ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims3/$OUT.$TAG 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0136-p3-acc-${TAG}\", \"exp\": \"E-0136\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs136_gs15.jsonl
  if [ $BN = zebra ]; then IT=/SSD/actquant_rloop/E-0132/p5/fresh_zebra120.json; SC="python /SSD/actquant_rloop/E-0132/code/score_p5.py"; else IT=p3/fresh120b.json; SC="python /SSD/actquant_rloop/E-0128/code125/score121.py"; fi
  ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=/SSD/actquant_rloop/E-0132/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton136a_${G}
    export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
    python -u /SSD/actquant_rloop/E-0132/code/run125.py --kv NONE --state $ARM --s32 $PLAN --state-bytes $PB --mb 0 --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items $IT --k $K --cap ${CAP:-16384} --max-seqs 128 --util 0.85 ${NARG} --out $OUT --tag $TAG > logs/acc_${OUT}_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; $SC $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs/acc_${OUT}_${TAG}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0136-p3-acc-${TAG}\", \"exp\": \"E-0136\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs136_gs15.jsonl
  rm -rf /tmp/triton136a_${G}
done < $Q
