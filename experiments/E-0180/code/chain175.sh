#!/bin/bash
# chain175.sh GPU : wait GPU < 100 MiB x3 (20 s apart), then p1all (qual + replays), gate on qual criteria, selftest, mklock175, scoring worker. STOP file /SSD/actquant_rloop/E-0180/STOP ends it.
G=${1:-6}; X=/SSD/actquant_rloop/E-0180; cd $X; mkdir -p out p3/logs; L=$X/out/chain.log
log() { echo "$(date -Is) $*" >> $L; }
n=0; while [ $n -lt 3 ]; do [ -e $X/STOP ] && { log STOP; exit 0; }; u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); if [ "$u" -lt 100 ]; then n=$((n+1)); else n=0; fi; sleep 20; done
log "GPU $G free; start p1all"
CUDA_VISIBLE_DEVICES=$G bash code/stages/p1all.sh > out/p1all.out 2>&1
log "p1all rc $?"
grep -q QUAL-DONE out/qual.out || { log "STOP: no QUAL-DONE"; exit 1; }
grep -E '^rc [1-9]' out/qual.out && { log "STOP: qual step failed"; exit 1; }
grep -rq c8bd92c0 out/t_dm0.log out/t_dm0.json 2>/dev/null || { log "STOP: t_dm0 sha not c8bd92c0"; exit 1; }
for dm in 0 5 6; do grep -q 6997856 out/ledger_hx_dm$dm.json out/ledger_hx_dm$dm.log 2>/dev/null || { log "STOP: ledger dm$dm != 6997856"; exit 1; }; done
source code/env170e.sh
python3 code/analysis175.py --selftest > out/selftest.log 2>&1 || { log "STOP: selftest failed"; exit 1; }
python3 code/mklock175.py > out/mklock.log 2>&1 || { log "STOP: mklock failed"; exit 1; }
log "qual ok; lock written; start worker"
bash code/queue_score170.sh $G $X/p3/queue/queue_score175.txt > p3/logs/worker$G.log 2>&1
log "worker rc $?"
