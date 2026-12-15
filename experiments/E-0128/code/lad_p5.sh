#!/bin/bash
# E-0128 p5 worker (gs15 aqrl_main). usage: lad_p4.sh <gpu> <queue>. queue lines "MB SEED". Claims via mkdir claims/. Fast path E125_FQ=1, cap 16384, 128 seqs, ladder lad_m<MB>.json. GPU must be fresh-free before each job.
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0128/p5; cd $X || exit 1; mkdir -p claims logs acc; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 20; done; return 0; }
while read MB K; do
  TAG=JL_m${MB}_k$K; [ -e claims/$TAG ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims/$TAG 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p5-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton_p5_${G} E125_FQ=1
    export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
    LJ=plans/lad_m${MB}.json; LAST=$(python3 -c "import json;print(json.load(open('$LJ'))['tags'][-1])")
    SB=$(python3 -c "import json;print(json.load(open('plans/runs.json'))['$LAST']['state_bytes'])"); ST=$(python3 -c "import json;print(json.load(open('plans/runs.json'))['$LAST']['state'])")
    python -u $X/code/run_p4.py --kv MIX --kvplan plans/kv_$LAST.json --state $ST --s32 plans/plan_$LAST.pt --state-bytes $SB --ladder $LJ --ladder-dir plans --mb $MB --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items ${ITEMS:-/SSD/actquant_rloop/E-0132/items/fresh120.json} --k $K --cap 16384 --max-seqs 128 --util 0.85 --out acc --tag $TAG > logs/$TAG.log 2>&1 && rm -rf acc/e67_* && \
    ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0128/code125/score121.py acc/${TAG}_pm.jsonl --out acc/pu_${TAG}.jsonl ) >> logs/$TAG.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0128-p5-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  rm -rf /tmp/triton_p5_${G}
done < $Q
