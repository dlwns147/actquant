#!/bin/bash
# exec_20: run inside container aqrl_main, detached. bash wait20.sh <run_id> "<gpu candidates, e.g. 1 5 6>" "<cmd>" [max_wait_s=10800]
# Polls every 60 s; the first candidate GPU with < 1 GiB used and no compute process gets the chain via job19.sh (which re-checks,
# writes launch / submitted / end lines to the gs15 jobs.jsonl and the log under results/logs/<run_id>.log). Gives up after max_wait_s.
RID=$1; CANDS=$2; CMD=$3; MAXW=${4:-10800}; C=/SSD/actquant_rloop/work/e98u_code/code; t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt $MAXW ]; do
  for g in $CANDS; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
    if [ "$u" -lt 1024 ] && ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)"; then
      echo "$(date -Is) GPU $g free -> launch $RID"; bash $C/job19.sh $RID $g "$CMD" && exit 0
    fi
  done
  sleep 60
done
echo "$(date -Is) gave up after $MAXW s"; exit 1
