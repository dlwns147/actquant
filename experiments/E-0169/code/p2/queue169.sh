#!/bin/bash
# queue169.sh GPU QUEUE : worker on one GPU; workers share the queue through claim dirs. line: TAG PLANFILE SEED ITEMS OUTDIR
# The GPU must show < 100 MiB (3 checks, 20 s apart) before each launch. STOP file in /SSD/actquant_rloop/E-0169/p2 ends the worker.
G=$1; Q=$2; P=/SSD/actquant_rloop/E-0169/p2; J=$P/jobs_remote.jsonl; mkdir -p $P/claims_$(basename $Q)
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || return 1; sleep 20; done; return 0; }
while read TAG PLAN SEED ITEMS OUT; do
  [ -z "$TAG" ] && continue
  mkdir $P/claims_$(basename $Q)/$TAG 2>/dev/null || continue
  until free; do sleep 60; [ -e $P/STOP ] && exit 0; done
  s=$(date +%s); echo "{\"run_id\": \"E-0169-p2-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $J
  ( source /SSD/actquant_rloop/E-0168/code/env168e.sh; export TRITON_CACHE_DIR=$P/triton_${TAG}; CUDA_VISIBLE_DEVICES=$G $P/code/serve169.sh $TAG $PLAN $SEED $ITEMS $OUT )
  rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0169-p2-$TAG\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": $G}" >> $J
  rm -rf $P/triton_${TAG}
done < $Q
