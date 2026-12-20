#!/bin/bash
# E-0179 S4 per-GPU queue: q2_179.sh GPU "k1 k2 ..." ; waits until the GPU shows < 100 MiB before each trace (never kills anything). events -> jobs_remote.jsonl
R=/SSD/actquant_rloop/E-0179; export CUDA_VISIBLE_DEVICES=$1
for k in $2; do
  while [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -ge 100 ]; do sleep 30; done
  echo "{\"run_id\": \"E-0179-S4-t$k\", \"event\": \"started\", \"gpu\": $1, \"t\": $(date +%s)}" >> $R/jobs_remote.jsonl
  bash $R/code/run3_179.sh $k > $R/logs/s4_run_t$k.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0179-S4-t$k\", \"event\": \"end\", \"rc\": $rc, \"gpu\": $1, \"t\": $(date +%s)}" >> $R/jobs_remote.jsonl
  [ $rc = 0 ] || exit $rc
done
