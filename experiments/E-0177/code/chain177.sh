#!/bin/bash
# chain177.sh: workers on GPUs 1-7 on queue_main.txt (36 lines), then score177 + analyze177 once all 36 end events (after line N0 of jobs_remote.jsonl) exist. STOP file ends it.
P=/SSD/actquant_rloop/E-0177; cd $P; N0=$(cat lock/N0.txt)
log() { echo "$(date -Is) $*" >> logs/chain177.log; }
log "main launch, workers on 1-7"
for g in 1 2 3 4 5 6 7; do setsid bash code/queue177.sh $g $P/queue_main.txt > logs/worker_main_g$g.log 2>&1 < /dev/null & done
while true; do
  [ -e $P/STOP ] && exit 0
  k=$(tail -n +$((N0+1)) jobs_remote.jsonl | grep -c '"event": "end"')
  [ "$k" -ge 36 ] && break
  sleep 60
done
log "36 main end events"
source /SSD/actquant_rloop/E-0173/code/env170_nearest.sh
python3 code/score177.py out results/scored177.jsonl >> logs/chain177.log 2>&1 && python3 code/analyze177.py results/scored177.jsonl items/math.json items/zebra.json results/p1_analysis >> logs/chain177.log 2>&1
log "chain done"
