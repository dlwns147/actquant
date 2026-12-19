#!/bin/bash
# queue169p4.sh GPU QUEUE : ONE worker per GPU (lock dir). Waits (holding no claim) until the GPU shows < 100 MiB three times 20 s apart, then claims the next unclaimed line in file order, runs it
# (serve169p4.sh) and scores it with score169.py. Resume = delete claims/TAG of a failed line (after writing the cause down) and start the worker again; rows already in TAG.jsonl are skipped by the runner.
# Line: TAG PLANFILE TASK SEED ITEMS OUTDIR CAP.  STOP file ends the worker.
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0169/p4; X168=/SSD/actquant_rloop/E-0168; J=$X/jobs_remote.jsonl; mkdir -p $X/claims $X/logs $X/locks
mkdir $X/locks/gpu$G 2>/dev/null || { echo "worker on GPU $G exists"; exit 3; }
trap 'rmdir $X/locks/gpu$G' EXIT
while true; do
  n=0; while [ $n -lt 3 ]; do [ -e $X/STOP ] && exit 0; u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); if [ "$u" -lt 100 ]; then n=$((n+1)); else n=0; fi; sleep 20; done
  TAG=; while read T PLAN TASK SEED ITEMS OUT CAP; do [ -z "$T" ] && continue; if mkdir $X/claims/$T 2>/dev/null; then TAG=$T; break; fi; done < $Q
  [ -z "$TAG" ] && exit 0
  s=$(date +%s); echo "{\"run_id\": \"E-0169-p4-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\", \"path\": \"chunk128\"}" >> $J
  ( source $X168/code/env168e.sh; export TRITON_CACHE_DIR=$X/triton_${TAG}; cd $X
    CUDA_VISIBLE_DEVICES=$G $X/code/serve169p4.sh $TAG $PLAN $TASK $SEED $ITEMS $OUT ${CAP:-16384} && \
    E169_RULER_ITEMS=/SSD/actquant_rloop/E-0169/p3/ruler/cells python $X/code/score169.py $OUT/$TAG.jsonl --task $TASK --out $OUT/pu_$TAG.jsonl > $OUT/$TAG.score.log 2>&1 )
  rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0169-p4-$TAG\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": $G}" >> $J
  rm -rf $X/triton_${TAG}
done
