#!/bin/bash
# E-0128 p56 (aqrl_main) detached waiter: for each TAG, wait for a GPU in {0,1,2,4,5,7} with <100 MiB twice 40 s apart, then p52acc.sh <g> <TAG> in background. usage: p56wait.sh TAG...
R=/SSD/actquant_rloop/E-0128; JL=$R/jobs_gs15.jsonl
used() { nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
for TAG in "$@"; do
  G=""
  while [ -z "$G" ]; do
    for g in 2 5 0 1 4 7; do
      [ -e $R/p54/gpu$g.lock ] && [ $(( $(date +%s) - $(stat -c %Y $R/p54/gpu$g.lock) )) -lt 300 ] && continue
      if [ "$(used $g)" -lt 100 ]; then sleep 40; if [ "$(used $g)" -lt 100 ]; then touch $R/p54/gpu$g.lock; G=$g; break; fi; fi
    done
    [ -z "$G" ] && sleep 60
  done
  echo "{\"run_id\": \"E-0128-p56-$TAG\", \"event\": \"started\", \"t\": $(date +%s), \"gpu\": $G}" >> $JL
  nohup bash $R/code/p52acc.sh $G $TAG > $R/logs/p56_$TAG.wrap.log 2>&1 &
  sleep 150   # let it occupy the GPU before the next pick
done
wait
