#!/bin/bash
# queue_score170.sh GPU QUEUE : worker of the E-0170 scoring queue (copy of E-0169 queue_score169.sh; E-0170 claim / score dirs). Columns TAG PLANFILE TASK SEED ITEMS OUTDIR CAP ENVFILE SERVEFILE.
# can use the p1 engine. Workers share one queue file through claim directories (a line runs once, in line order). Line: TAG PLANFILE TASK SEED ITEMS OUTDIR CAP ENVFILE SERVEFILE
# Resume: delete claims/TAG of an unfinished line and start the worker again; run168.py skips item ids already in TAG.jsonl. The GPU must show < 100 MiB (checked 3 times, 20 s apart) before every launch.
G=$1; Q=$2; X=/SSD/actquant_rloop/E-0173/p3; X168=/SSD/actquant_rloop/E-0168; J=$X/jobs_remote.jsonl; mkdir -p $X/claims $X/logs
free() { for i in 1 2 3; do u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ] || return 1; sleep 20; done; return 0; }
while read TAG PLAN TASK SEED ITEMS OUT CAP ENVF SERVE; do
  [ -z "$TAG" ] && continue
  mkdir $X/claims/$TAG 2>/dev/null || continue
  ARM=${TAG%%_*}; python3 /SSD/actquant_rloop/E-0173/code/gate173.py $ARM > $X/logs/gate_$TAG.log 2>&1 || { echo "{\"run_id\": \"E-0173-$TAG\", \"event\": \"gate_fail\", \"arm\": \"$ARM\"}" >> $J; echo GATE-FAIL > $X/claims/$TAG/GATE_FAIL; continue; }     # E-0173: Stop-if gates (replay, qualification) per arm
  [ -n "$E170_SKIPFREE" ] || until free; do sleep 60; [ -e $X/STOP ] && exit 0; done      # E170_SKIPFREE=1: the caller (chain170.sh stage) already holds the GPU
  [ "$ENVF" = "-" ] || [ -z "$ENVF" ] && ENVF=$X168/code/env168e.sh; [ "$SERVE" = "-" ] || [ -z "$SERVE" ] && SERVE=$X168/code/serve168.sh
  s=$(date +%s); echo "{\"run_id\": \"E-0173-$TAG\", \"event\": \"started\", \"t\": $s, \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\"}" >> $J
  ( source $ENVF; export TRITON_CACHE_DIR=$X/triton_${TAG}; cd $X
    CUDA_VISIBLE_DEVICES=$G $SERVE $TAG $PLAN $TASK $SEED $ITEMS $OUT ${CAP:-16384} && \
    python /SSD/actquant_rloop/E-0169/p4/code/score169.py $OUT/$TAG.jsonl --task $TASK --out $OUT/pu_$TAG.jsonl > $OUT/$TAG.score.log 2>&1 )
  rc=$?; e=$(date +%s); echo "{\"run_id\": \"E-0173-$TAG\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"gpu\": $G}" >> $J
  rm -rf $X/triton_${TAG}
done < $Q
