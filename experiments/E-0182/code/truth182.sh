#!/bin/bash
# E-0182 step 3: generate the 6 plans on the SAME item set, same seed 182001, quad codec (DM 1), cap 16384, one GPU, serial (HX1017 first).
# usage: truth182.sh GPU TAG ITEMS PLAN...    outputs /SSD/actquant_rloop/E-0182/truth/out_<TAG>/<PLAN>_<TAG>.jsonl (resumable: finished items skipped)
G=$1; TAG=$2; ITEMS=$3; shift 3; X=/SSD/actquant_rloop/E-0182; X180=/SSD/actquant_rloop/E-0180; OUT=$X/truth/out_$TAG; mkdir -p $OUT; J=$X/truth/jobs_remote.jsonl
for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || { echo "GPU $G busy ($u MiB)"; exit 9; }; sleep 5; done
source $X180/code/env170_quad.sh; export CUDA_VISIBLE_DEVICES=$G
for P in "$@"; do
  s=$(date +%s); echo "{\"run_id\": \"E-0182-${P}_${TAG}\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $J
  export TRITON_CACHE_DIR=$X/truth/triton_${P}_${TAG}
  $X180/code/serve170.sh ${P}_${TAG} $X/plans/$P.pt math 182001 $ITEMS $OUT 16384; rc=$?
  e=$(date +%s); echo "{\"run_id\": \"E-0182-${P}_${TAG}\", \"event\": \"end\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": $G}" >> $J; rm -rf $TRITON_CACHE_DIR
done
echo TRUTH-DONE
