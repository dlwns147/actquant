#!/bin/bash
# queue169c.sh GPU QUEUE : waits (holding no claim) until the GPU is < 100 MiB (3 checks, 20 s apart), then claims the next unclaimed line, runs it on the chunk path, repeats. STOP file ends it.
G=$1; Q=$2; P=/SSD/actquant_rloop/E-0169/p2; J=$P/jobs_remote.jsonl; CL=$P/claims_c_$(basename $Q); mkdir -p $CL
while true; do
  n=0; while [ $n -lt 3 ]; do [ -e $P/STOP ] && exit 0; u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); if [ "$u" -lt 100 ]; then n=$((n+1)); else n=0; fi; sleep 20; done
  TAG=; while read T PLAN SEED ITEMS OUT; do [ -z "$T" ] && continue; if mkdir $CL/$T 2>/dev/null; then TAG=$T; break; fi; done < $Q
  [ -z "$TAG" ] && exit 0
  s=$(date +%s); echo "{\"run_id\": \"E-0169-p2-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": $G, \"path\": \"chunk128\"}" >> $J
  ( source /SSD/actquant_rloop/E-0168/code/env168e.sh; export TRITON_CACHE_DIR=$P/triton_${TAG}; CUDA_VISIBLE_DEVICES=$G $P/code/serve169c.sh $TAG $PLAN $SEED $ITEMS $OUT )
  rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0169-p2-$TAG\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": $G}" >> $J
  rm -rf $P/triton_${TAG}
done
