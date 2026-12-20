#!/bin/bash
# chain176p4.sh: main workers on GPUs 1-7, then score + analyse once 16 main end events (after line N0 of jobs_remote.jsonl) exist
P=/SSD/actquant_rloop/E-0176; cd $P; X=/SSD/actquant_rloop/E-0168; N0=$(cut -d' ' -f1 lock/N0.txt)
log() { echo "$(date -Is) $*" >> logs/chain176.log; }
log "p4 main launch, workers on 1-7"
for g in 1 2 3 4 5 6 7; do setsid bash code/queue176.sh $g $P/queue_main.txt > logs/worker_main_g$g.log 2>&1 < /dev/null & done
while true; do
  [ -e $P/STOP ] && exit 0
  k=$(tail -n +$((N0+1)) jobs_remote.jsonl | grep 'p1-' | grep -c '"event": "end"')
  [ "$k" -ge 16 ] && break
  sleep 60
done
log "16 main end events"
source $X/code/env168e.sh; export PYTHONPATH=/SSD/actquant_rloop/E-0128/code125:$PYTHONPATH
python3 code/score176.py out results/scored176.jsonl >> logs/chain176.log 2>&1 && python3 code/analyze176.py results/scored176.jsonl results/p1_analysis >> logs/chain176.log 2>&1
log "chain p4 done"
