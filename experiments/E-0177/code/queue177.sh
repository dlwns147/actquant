#!/bin/bash
# queue177.sh GPU QUEUE : worker on ONE GPU; waits for < 100 MiB (3 checks, 20 s apart, jitter, re-check), claims the next unclaimed line, runs it, repeats. Line: TAG ENV PLAN TASK SEED ITEMS OUTDIR ; ENV = nearest | quad (E-0173 env170_*.sh, serve177.sh) or pace (pace177.sh; PLAN ignored). STOP file ends it.
G=$1; Q=$2; P=/SSD/actquant_rloop/E-0177; J=$P/jobs_remote.jsonl; CL=$P/claims_$(basename $Q); mkdir -p $CL
while true; do
  n=0; while [ $n -lt 3 ]; do [ -e $P/STOP ] && exit 0; u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); if [ "$u" -lt 100 ]; then n=$((n+1)); else n=0; fi; sleep 20; done
  sleep $((RANDOM % 40)); u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || continue
  TAG=; while read T ENVK PLAN TASK SEED ITEMS OUT; do [ -z "$T" ] && continue; if mkdir $CL/$T 2>/dev/null; then TAG=$T; break; fi; done < $Q
  [ -z "$TAG" ] && exit 0
  s=$(date +%s); echo "{\"run_id\": \"E-0177-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $J
  if [ "$ENVK" = pace ]; then ( export TRITON_CACHE_DIR=$P/triton_${TAG}; CUDA_VISIBLE_DEVICES=$G $P/code/pace177.sh $TAG $TASK $SEED $ITEMS $OUT )
  else ( source /SSD/actquant_rloop/E-0173/code/env170_${ENVK}.sh; export TRITON_CACHE_DIR=$P/triton_${TAG}; CUDA_VISIBLE_DEVICES=$G $P/code/serve177.sh $TAG $PLAN $TASK $SEED $ITEMS $OUT ); fi
  rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0177-$TAG\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": $G}" >> $J
  rm -rf $P/triton_${TAG}
done
