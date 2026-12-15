#!/bin/bash
# E-0132 p2 worker (gs15 aqrl_main). usage: ls132.sh <gpu> <queue>. queue lines "MB LS SEED" (LS = switch length L*, tokens; 0 = none). Claims via mkdir claims/. Same fast path as E-0128 acc128c.sh (K3, S20, E125_FQ=1, cap 16384, 128 seqs).
# Before EACH job GPU must be fresh-free (<1500 MiB x3). Tag K3-LS20_m<MB>_k<SEED>.
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0132; cd $X || exit 1; mkdir -p claims logs acc; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 20; done; return 0; }
while read MB LS K; do
  TAG=K3-LS20_m${MB}_k$K; [ -e claims/$TAG ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims/$TAG 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0132-p2-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton132_${G} E132_LS=$LS E125_FQ=1
    export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
    python -u $X/code/run125.py --kv K3 --state S20 --s32 /SSD/actquant_rloop/E-0121/plans/plan_S20.pt --mb $MB --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items items/pilot118.json --k $K --cap ${CAP:-16384} --max-seqs 128 --util 0.85 ${NARG} --out acc --tag $TAG > logs/$TAG.log 2>&1 && \
    ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0128/code125/score121.py acc/${TAG}_pm.jsonl --out acc/pu_${TAG}.jsonl ) >> logs/$TAG.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0132-p2-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  rm -rf /tmp/triton132_${G}
done < $Q
