#!/bin/bash
# E-0135 p1 step 0 worker (gs15 aqrl_main). usage: p0.sh <gpu> <MB> <seed>. K3-S30 on dev pilot118; MB=0 -> uncapped (1e4 MB budget, no eviction). env CAP/NARG/OUT for smoke.
G=$1; MB=$2; K=$3; X=/SSD/actquant_rloop/E-0135; C=/SSD/actquant_rloop/E-0132; cd $X || exit 1; OUT=${OUT:-acc0}; mkdir -p logs $OUT items; cp -n $C/items/pilot118.json items/; export CUDA_VISIBLE_DEVICES=$G
TAG=K3-S30_m${MB}_k$K; s=$(date +%s); echo "{\"run_id\": \"E-0135-p0-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$C/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton135_${G}
  export E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
  python -u $C/code/run125.py --kv K3 --state S30 --s32 /SSD/actquant_rloop/E-0121/plans/plan_S30.pt --mb $MB --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items items/pilot118.json --k $K --cap ${CAP:-16384} --max-seqs 128 --util 0.85 ${NARG} --out $OUT --tag $TAG > logs/p0_${OUT}_${TAG}.log 2>&1 && rm -rf $OUT/e67_* && \
  ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0128/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs/p0_${OUT}_${TAG}.log 2>&1 )
rc=$?; echo "{\"run_id\": \"E-0135-p0-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
rm -rf /tmp/triton135_${G}
