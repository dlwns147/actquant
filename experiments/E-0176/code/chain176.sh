#!/bin/bash
# chain176.sh : after the preflight worker (GPU 3) has written its 8 rows, gate on them, then run the main queue on GPU 3, then score + analyse. Detached; log logs/chain176.log. STOP file ends it.
P=/SSD/actquant_rloop/E-0176; cd $P; J=$P/jobs_remote.jsonl; log() { echo "$(date -Is) $*"; }
touch $J
while [ "$(grep -c '"end"' $J)" -lt 8 ]; do [ -e $P/STOP ] && exit 0; [ "$(grep -c '"status": "failed"' $J)" -ge 1 ] && { log "preflight job failed -> chain stops (no main queue)"; exit 3; }; sleep 60; done
n=$(cat out_pf/pf_a?_*.jsonl 2>/dev/null | grep -c '"hit_cap"'); log "preflight rows $n / 8"
[ "$n" = 8 ] || { log "preflight incomplete -> stop"; exit 4; }
python3 - <<'PY' > logs/pf_gate.txt 2>&1 || { echo "pf gate failed"; exit 5; }
import json,glob
for f in sorted(glob.glob('/SSD/actquant_rloop/E-0176/out_pf/timing_pf_*.jsonl')):
    d=json.loads(open(f).readline()); print(d['arm'],d['kv'],d['state'][:12],'tok',d['tok'],'wall',round(d['wall']),'tok/s',round(d['tok_per_s'],1),'per_row_MiB',round(d['per_row_mib']),'peak',round(d['peak_gib'],1))
PY
cat logs/pf_gate.txt >> logs/chain176.log
setsid bash code/queue176.sh 3 $P/queue_main.txt > logs/worker_main_g3.log 2>&1 < /dev/null
n=$(grep -c '"end"' $J); log "main queue worker exited; end events $n"
source /SSD/actquant_rloop/E-0168/code/env168e.sh
export PYTHONPATH=/SSD/actquant_rloop/E-0128/code125:$PYTHONPATH
python3 code/score176.py out results/scored176.jsonl >> logs/chain176.log 2>&1 && python3 code/analyze176.py results/scored176.jsonl results/p1_analysis >> logs/chain176.log 2>&1
log "chain done"
