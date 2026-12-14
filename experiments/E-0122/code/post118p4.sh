#!/bin/bash
# E-0118 p4 finisher: waits for the six chains E-0118-p4-g{0,1,2,4,5,7} (end events in gs15 jobs.jsonl; one line per 60 s poll), then
# scores p4 rows (score118p4: E-0106 RULER scorer), runs ana118p4 (tables) and cmp118p4 (run-time vs ledger eviction counters, checks),
# pulls p4 / p4smoke rows + outputs + logs to results/gs15/, appends the gs15 end events of p4 to jobs.jsonl, writes results/probes/p4_tables.md,
# removes gs15 caches and kernel-plan copies.  usage: bash post118p4.sh
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118; SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
while true; do
  n=$($SSH "grep -c '\"run_id\": \"E-0118-p4-g[0-9]\", \"event\": \"end\"' /SSD/actquant_rloop/E-0118/jobs.jsonl")
  f=$($SSH "ls /SSD/actquant_rloop/E-0118/p4/timing_*.jsonl 2>/dev/null | wc -l")
  echo "[post118p4] $(date -Is) chains ended ${n:-0}/6, jobs finished ${f:-0}/24"
  [ "${n:-0}" -ge 6 ] && break
  sleep 60
done
$SSH "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0118/code/env118s.sh >/dev/null 2>&1; X=/SSD/actquant_rloop/E-0118; cd \$X; python code/score118p4.py p4 p4/per_unit.jsonl 2>&1 | tail -1; python code/score118p4.py p4smoke p4smoke/per_unit.jsonl 2>&1 | tail -1; python code/ana118p4.py p4/per_unit.jsonl p4 ana118p4.json > ana118p4.txt 2>&1; tail -2 ana118p4.txt; source code/env118v.sh; python code/cmp118p4.py p4 > p4/cmp118p4.txt 2>&1; tail -3 p4/cmp118p4.txt'"
mkdir -p $X/results/gs15/p4 $X/results/gs15/p4smoke
rsync -a --exclude 'e67_*' -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/p4/ $X/results/gs15/p4/
rsync -a --exclude 'e67_*' -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/p4smoke/ $X/results/gs15/p4smoke/
rsync -a -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/ana118p4.json gs02-gs15:/SSD/actquant_rloop/E-0118/ana118p4.txt $X/results/gs15/
rsync -a -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/logs/ $X/results/gs15/logs/
$SSH "grep 'E-0118-p4' /SSD/actquant_rloop/E-0118/jobs.jsonl | grep '\"end\"'" | while read -r l; do grep -qF "$l" $X/jobs.jsonl || echo "$l" >> $X/jobs.jsonl; done
{ echo "# E-0118 p4 tables (ana118p4.py, $(date -u +%FT%TZ))"; echo; cat $X/results/gs15/ana118p4.txt; echo; echo '### known-answer counters (cmp118p4.py)'; echo '```'; cat $X/results/gs15/p4/cmp118p4.txt; echo '```'; } > $X/results/probes/p4_tables.md && echo "[post118p4] tables -> results/probes/p4_tables.md"
$SSH "docker exec aqrl_main bash -c 'cd /SSD/actquant_rloop/E-0118 && rm -rf triton vllm_cache p4/e67_* p4smoke/e67_*'" && echo "[post118p4] gs15 caches / kernel-plan copies removed"
echo "[post118p4] done $(date -Is)"
