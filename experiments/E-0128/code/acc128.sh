#!/bin/bash
# E-0128 p3b step 4: accuracy worker (gs15 aqrl_main). usage: acc128.sh <gpu> ; claims jobs from p3b/queue.txt (lines: tag seed mb) with mkdir p3b/claims/<tag>_k<seed>.
# One job = one plan x one seed: 120 pilot items, cap 16384, E-0125 fast path (E125_FQ=1 run125.py), p1d rules (ROWS 520, RECLAIM dead, OWNERCHK), then score121 -> p3b/acc/pu_<tag>_k<seed>.jsonl. cwd /SSD/actquant_rloop/E-0128/p3b
G=$1; X=/SSD/actquant_rloop/E-0128; cd $X/p3b || exit 1; mkdir -p claims logs acc; export CUDA_VISIBLE_DEVICES=$G
while read TAG K MB; do
  mkdir claims/${TAG}_k$K 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0128-p3b-acc-${TAG}-k$K\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  ( source $X/code125/env128a.sh; export TRITON_CACHE_DIR=/tmp/triton128a_${G}
    export E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
    SB=$(python3 -c "import json;print(json.load(open('runs.json'))['$TAG']['state_bytes'])"); ST=$(python3 -c "import json;print(json.load(open('runs.json'))['$TAG']['state'])")
    python -u $X/code125/run125.py --kv MIX --kvplan kv_$TAG.json --mb $MB --state $ST --s32 plan_$TAG.pt --state-bytes $SB --res $X/code125/reservation.json --items items/pilot118.json --k $K --cap 16384 --max-seqs 128 --util 0.85 --out acc --tag ${TAG}_k$K > logs/${TAG}_k$K.log 2>&1 && rm -rf acc/e67_* && \
    ( source $X/code125/env128as.sh; python $X/code125/score121.py acc/${TAG}_k${K}_pm.jsonl --out acc/pu_${TAG}_k$K.jsonl ) >> logs/${TAG}_k$K.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0128-p3b-acc-${TAG}-k$K\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  rm -rf /tmp/triton128a_${G}
done < queue.txt
