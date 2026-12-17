#!/bin/bash
# p76 lane waiter (detached): start a claim worker on every GPU in {1,7,0,2,4,5} that is < 100 MiB twice 40 s apart (never 3, 6) until all shards of <stage> are claimed. usage: wait76.sh <set> <stage>
R=/SSD/actquant_rloop/E-0128; cd $R; SET=$1; ST=$2; N=$(ls p76/tags/${ST}_L*.txt | wc -l)
used() { nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
while [ $(ls -d p76/claim_${SET}_$ST/L* 2>/dev/null | wc -l) -lt $N ]; do
  for g in 1 7 0 2 4 5; do
    [ -e p76/gpu$g.lock ] && [ $(( $(date +%s) - $(stat -c %Y p76/gpu$g.lock) )) -lt 900 ] && continue
    if [ "$(used $g)" -lt 100 ]; then sleep 40; if [ "$(used $g)" -lt 100 ]; then touch p76/gpu$g.lock
      echo "{\"run_id\": \"E-0128-p76-${ST}\", \"event\": \"started\", \"t\": $(date +%s), \"gpu\": $g}" >> jobs_gs15.jsonl
      setsid nohup bash code76/claim76.sh $g $SET $ST > logs/p76_claim_${ST}_g$g.log 2>&1 < /dev/null &
      sleep 200; fi; fi
  done; sleep 60
done
