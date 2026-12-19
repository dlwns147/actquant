#!/bin/bash
# queue168.sh GPU QUEUE : worker on one GPU (inside aqrl_main); several workers (one per GPU) share one queue file through claim directories (an item is run once, in line order).
# queue line: TAG PLANFILE TASK SEED ITEMS OUTDIR [CAP]      (TAG names the rows file OUTDIR/TAG.jsonl and the per-unit file OUTDIR/pu_TAG.jsonl)
# Resume: a rerun skips lines whose claim dir exists AND whose pu_ file exists; rows already written are skipped by run168.py. Jobs.jsonl lines in /SSD/actquant_rloop/E-0168/jobs.jsonl.
# The line's GPU must show < 100 MiB before the launch (checked three times, 20 s apart); never run while another worker holds the GPU.
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0168; J=$X/jobs.jsonl; mkdir -p $X/claims $X/logs
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || return 1; sleep 20; done; return 0; }
while read TAG PLAN TASK SEED ITEMS OUT CAP; do
  [ -z "$TAG" ] && continue
  mkdir $X/claims/$TAG 2>/dev/null || continue
  until free; do sleep 60; [ -e $X/STOP ] && exit 0; done
  s=$(date +%s); echo "{\"run_id\": \"E-0168-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\"}" >> $J
  ( source $X/code/env168e.sh; export TRITON_CACHE_DIR=$X/triton_${TAG}; cd $X
    CUDA_VISIBLE_DEVICES=$G $X/code/serve168.sh $TAG $PLAN $TASK $SEED $ITEMS $OUT ${CAP:-16384} && \
    python $X/code/score168.py $OUT/$TAG.jsonl --task $TASK --out $OUT/pu_$TAG.jsonl > $OUT/$TAG.score.log 2>&1 )
  rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0168-$TAG\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": $G}" >> $J
  rm -rf $X/triton_${TAG}
done < $Q
