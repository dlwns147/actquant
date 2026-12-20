#!/bin/bash
# poc178.sh: waits for chain178 'chain done' (stops on FAILED/failed), builds the PoC items+queue, runs workers on gs15 GPUs 0-7 (each takes a GPU only when free), scores, compares.
R=/SSD/actquant_rloop/E-0178; P=$R/poc; mkdir -p $P/out; cd $R
log() { echo "$(date -Is) $*" >> logs/poc178.log; }
log "poc waiting for chain done"
while ! grep -q "chain done" logs/chain178.log; do grep -qE "FAILED|failed" <(tail -n 3 logs/chain178.log) && { log "chain failed -> poc not started"; exit 3; }; [ -e $P/STOP ] && exit 0; sleep 60; done
source /SSD/actquant_rloop/E-0173/code/env170_quad.sh
python3 code/mkpoc178.py $R >> logs/poc178.log 2>&1 || { log "mkpoc failed"; exit 4; }
N=$(grep -c . $P/queue.txt); log "poc launch: $N arms x 200 MATH, seed 162001"
for g in 0 1 2 3 4 5 6 7; do setsid bash code/qpoc178.sh $g > logs/poc_worker_g$g.log 2>&1 < /dev/null & done
while [ "$(grep -c 'E-0178-poc-.*"event": "end"' jobs_remote.jsonl)" -lt "$N" ]; do [ -e $P/STOP ] && exit 0; sleep 60; done
python3 /SSD/actquant_rloop/E-0177/code/score177.py $P/out $P/scored.jsonl >> logs/poc178.log 2>&1 && python3 code/cmppoc178.py $P/scored.jsonl >> logs/poc178.log 2>&1
log "poc done"
