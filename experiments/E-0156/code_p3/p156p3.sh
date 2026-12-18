#!/bin/bash
# E-0156 p3 accuracy worker for the PACE-4/8 arm (and any arm of p156.sh): p156.sh with run131p.py (code_p3). ARM PACE48 = fqpace path (no plan file, PLAN '-').
# usage: p156p3.sh <gpu> <queue>; queue lines "TAG ARM PLAN PLANBYTES BENCH(math|zebra) KS"; env CAP, OUT (default acc156p3), SMOKE=1, PACE_OFF, PACE_CHECK
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0156; R=/SSD/actquant_rloop/E-0128; E132=/SSD/actquant_rloop/E-0132; cd $X || exit 1; OUT=${OUT:-acc156p3}; mkdir -p claims logs $OUT; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || return 1; sleep 20; done; return 0; }
while read TAG ARM PLAN PB BN KS; do
  FT=${OUT}_${TAG}; [ -e claims/$FT ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims/$FT 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0156-${FT}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs.jsonl
  if [ $BN = zebra ]; then IT=$X/items/zebra120.json; SC="python $E132/code/score_p5.py"; else IT=$X/items/math120.json; SC="python $R/code125/score121.py"; fi
  [ -n "$SMOKE" ] && IT=$X/items/${BN}_smoke.json
  ( source $R/code125/env128a.sh; export PYTHONPATH=$X/code_p3:$R/code52:/SSD/actquant_rloop/E-0054/StateQuant/src:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton156p3_${G}
    export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
    if [ $ARM = fp32 ]; then export E125_FQ=0; ST=(--state fp32); elif [ $ARM = PACE48 ]; then ST=(--state PACE48 --state-bytes $PB); else ST=(--state $ARM --s32 $PLAN --state-bytes $PB); fi
    python -u $X/code_p3/run131p.py --kv K3 "${ST[@]}" --mb 0 --res $R/code125/reservation.json --items $IT --k $KS --cap ${CAP:-16384} --max-seqs 128 --util 0.85 --out $OUT --tag $TAG > logs/acc_${FT}.log 2>&1 && rm -rf $OUT/e67_* && \
    ( source $R/code125/env128as.sh; $SC $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs/acc_${FT}.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0156-${FT}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs.jsonl
  rm -rf /tmp/triton156p3_${G}
done < $Q
