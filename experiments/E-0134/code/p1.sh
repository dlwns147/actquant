#!/bin/bash
# E-0134 p1 step 1 worker (gs15 aqrl_main). usage: p1.sh <gpu> <queue>. queue lines "ARM MB SEED"; ARM = RFIT44 | RPCA44. K3 KV, dev pilot118 items, cap 16384, same fast path as E-0132 p2/p3 (E125_FQ=1) with fqr134 state.
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0134; cd $X || exit 1; OUT=${OUT:-acc}; mkdir -p claims logs $OUT items; export CUDA_VISIBLE_DEVICES=$G
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 1500 ] || return 1; sleep 20; done; return 0; }
SB=${SB:-18382848}   # r=44: coefficients 17,301,504 + projector share 17,301,504/16 = 1,081,344
while read ARM MB K; do
  TAG=K3-${ARM}_m${MB}_k$K; [ -e claims/$OUT.$TAG ] && continue
  until free; do sleep 60; [ -e STOP ] && exit 0; done
  mkdir claims/$OUT.$TAG 2>/dev/null || continue
  s=$(date +%s); echo "{\"run_id\": \"E-0134-p1-${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  ( source /SSD/actquant_rloop/E-0128/code125/env128a.sh; export PYTHONPATH=$X/code:$PYTHONPATH TRITON_CACHE_DIR=/tmp/triton134_${G} E125_FQ=1
    export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
    case $ARM in RFIT44) export E134_RK=fit:44;; RPCA44) export E134_RK=pca:44;; esac
    python -u $X/code/run134.py --kv K3 --state RK44 --state-bytes $SB --s32 $X/results/p1/step0_fit44_bases.pt --mb $MB --res /SSD/actquant_rloop/E-0128/code125/reservation.json --items items/pilot118.json --k $K --cap ${CAP:-16384} --max-seqs 128 --util 0.85 ${NARG} --out $OUT --tag $TAG > logs/p1_${OUT}_$TAG.log 2>&1 && \
    ( source /SSD/actquant_rloop/E-0128/code125/env128as.sh; python /SSD/actquant_rloop/E-0128/code125/score121.py $OUT/${TAG}_pm.jsonl --out $OUT/pu_${TAG}.jsonl ) >> logs/p1_${OUT}_$TAG.log 2>&1 )
  rc=$?; echo "{\"run_id\": \"E-0134-p1-${TAG}\", \"event\": \"end\", \"rc\": $rc, \"t\": $(date +%s), \"start\": $s, \"gpu\": $G}" >> $X/jobs_gs15.jsonl
  rm -rf /tmp/triton134_${G}
done < $Q
