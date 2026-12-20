#!/bin/bash
# E-0179 per-GPU queue: q179.sh GPU "k1 k2 ..." (sequential run179.sh per trace; events -> /SSD/actquant_rloop/E-0179/jobs_remote.jsonl)
R=/SSD/actquant_rloop/E-0179; export CUDA_VISIBLE_DEVICES=$1
for k in $2; do
  echo "{\"run_id\": \"E-0179-t$k\", \"event\": \"started\", \"gpu\": $1, \"t\": $(date +%s)}" >> $R/jobs_remote.jsonl
  bash $R/code/run179.sh $k > $R/logs/run_t$k.log 2>&1; rc=$?
  echo "{\"run_id\": \"E-0179-t$k\", \"event\": \"end\", \"rc\": $rc, \"gpu\": $1, \"t\": $(date +%s)}" >> $R/jobs_remote.jsonl
  [ $rc = 0 ] || exit $rc
done
