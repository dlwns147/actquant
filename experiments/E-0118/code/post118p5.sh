#!/bin/bash
# E-0118 p5 finisher: waits until the dispatcher (p5disp.py) is finished (its log's last poll has todo 0 and nothing running, or ends by 'budget stop'), then scores pilot5 rows
# (score118), runs ana118p5 over pilot + pilot2 + pilot3 + pilot5 per_unit, pulls results to results/gs15, appends gs15 p5 end events to jobs.jsonl, writes
# results/probes/p5_tables.md, removes gs15 caches / kernel-plan copies / oracle dumps.  One line per 60 s poll.  usage: bash post118p5.sh   (INTERIM=1: analysis only, no waiting / cleanup)
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118; SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"; LOG=/login2-data/leesangjun/SJ/actquant/rloop/process/helpers/E-0118-p5disp2.log
if [ -z "$INTERIM" ]; then
  while true; do
    l=$(tail -1 $LOG); s=$($SSH "grep -c '\"E-0118-p5-.*\"event\": \"submitted\"' /SSD/actquant_rloop/E-0118/jobs.jsonl; grep -c '\"E-0118-p5-.*\"event\": \"end\"' /SSD/actquant_rloop/E-0118/jobs.jsonl" | paste -sd' ')
    echo "[post118p5] $(date -Is) submitted/ended: $s | $l" | cut -c1-260
    set -- $s; if [ "$1" = "$2" ] && [ -n "$1" ] && echo "$l" | grep -q "running \[\]"; then n=$(echo "$l" | grep -o 'todo [0-9]*' | cut -d' ' -f2); { [ "$n" = 0 ] || grep -q 'budget stop' $LOG; } && break; fi
    sleep 60
  done
fi
$SSH "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0118/code/env118s.sh; cd \$TF5; X=/SSD/actquant_rloop/E-0118; python \$X/code/score118.py \$(ls \$X/pilot5/*_pm.jsonl | paste -sd,) --out \$X/pilot5/per_unit.jsonl 2>&1 | tail -1; cd \$X; python code/ana118p5.py pilot/per_unit.jsonl,pilot2/per_unit.jsonl,pilot3/per_unit.jsonl,pilot5/per_unit.jsonl items/pilot118.json \"pilot/timing_*,pilot2/timing_*,pilot3/timing_*,pilot5/timing_*\" ana118p5.json > ana118p5.txt 2>&1; tail -3 ana118p5.txt'"
mkdir -p $X/results/gs15/pilot5
rsync -a --exclude 'e67_*' --exclude '*_pm.jsonl' -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/pilot5/ $X/results/gs15/pilot5/
rsync -a -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/ana118p5.json gs02-gs15:/SSD/actquant_rloop/E-0118/ana118p5.txt $X/results/gs15/
rsync -a -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/logs/ $X/results/gs15/logs/
rsync -a -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/plans_p5/ $X/results/gs15/plans_p5/
for o in S15 S25 S40 S50; do mkdir -p $X/results/gs15/oracle_$o; rsync -a --exclude 'e67' --exclude '*.pt' -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/oracle_$o/ $X/results/gs15/oracle_$o/; done
$SSH "grep 'E-0118-p5' /SSD/actquant_rloop/E-0118/jobs.jsonl | grep '\"end\"'" | while read -r l; do grep -qF "$l" $X/jobs.jsonl || echo "$l" >> $X/jobs.jsonl; done
python3 $X/code/tab118p5.py $X/results/gs15/ana118p5.json 112,128,144,160,192 > $X/results/probes/p5_tables.md && echo "[post118p5] tables -> results/probes/p5_tables.md"
[ -n "$INTERIM" ] && { echo "[post118p5] interim done"; exit 0; }
$SSH "docker exec aqrl_main bash -c 'cd /SSD/actquant_rloop/E-0118 && rm -rf triton vllm_cache pilot5/e67_* oracle_S*/e67 oracle_S*/dump_K3S5.pt'" && echo "[post118p5] gs15 caches / kernel-plan copies / oracle dumps removed"
echo "[post118p5] done $(date -Is)"
