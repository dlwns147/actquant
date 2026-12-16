#!/bin/bash
# E-0128 p50 worker (gs15 aqrl_main). usage: p50run.sh <gpu> <TAG>...  For each TAG (P50..): wait until GPU < 100 MiB and no p48run/p49u/p39run/p37run chain on it, then smoke (S<TAG>, 1 item, seed 6) once, then the real job.
# p12acc.sh exits 1 after a successful job, so success is judged from the output files, never from its exit code.
G=$1; shift; R=/SSD/actquant_rloop/E-0128; X=/SSD/actquant_rloop/E-0132; cd $R
busy() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -ge 100 ] || ps aux | grep -v grep | grep -E "(p48run|p49u|p39run|p37run|p12acc)\.sh $G " | grep -q .; }
waitfree() { while :; do busy || { sleep 25; busy || break; }; sleep 60; done; }
for TAG in "$@"; do
  [ -d $X/claims12/$TAG ] && continue
  [ -d $X/claims12/S$TAG ] && [ ! -s $X/acc12/S${TAG}_pm.jsonl ] && continue
  if [ ! -s $X/acc12/S${TAG}_pm.jsonl ]; then
    waitfree; ITEMS=p50_smoke1.json bash $R/p12/p12acc.sh $G S$TAG
    [ -s $X/acc12/S${TAG}_pm.jsonl ] && [ -s $X/acc12/pu_S${TAG}.jsonl ] || { echo "smoke $TAG failed"; echo "{\"run_id\": \"E-0128-p50-smoke-$TAG\", \"event\": \"failed\", \"t\": $(date +%s), \"gpu\": $G}" >> $R/jobs_gs15.jsonl; exit 1; }
  fi
  [ -d $X/claims12/$TAG ] && continue
  waitfree; bash $R/p12/p12acc.sh $G $TAG
  [ -s $X/acc12/pu_${TAG}.jsonl ] || { echo "job $TAG failed"; exit 1; }
done
