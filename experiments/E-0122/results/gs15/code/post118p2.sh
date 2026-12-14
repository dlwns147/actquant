#!/bin/bash
# E-0118 p2 finisher: wait until the six p2 chains (E-0118-p2-g{0,1,2,4,5,7}) have end events in gs15 jobs.jsonl, then score pilot2 rows
# (score118, finalize87), run ana118p2 over p1 pilot/per_unit (PK / SPK at 64, 160) + pilot2/per_unit, pull to results/gs15, append the gs15
# end events of p2 to experiments/E-0118/jobs.jsonl. One ssh per 60 s poll (origin.conf ControlMaster).  usage: bash post118p2.sh [once]
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
need=6
while true; do
  n=$($SSH "grep -c '\"run_id\": \"E-0118-p2-g[0-9]\", \"event\": \"end\"' /SSD/actquant_rloop/E-0118/jobs.jsonl")
  [ "${n:-0}" -ge $need ] && break
  [ "$1" = once ] && { echo "chains ended: ${n:-0}/$need"; break; }
  sleep 60
done
$SSH "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0118/code/env118s.sh; cd \$TF5; X=/SSD/actquant_rloop/E-0118; python \$X/code/score118.py \$(ls \$X/pilot2/*_pm.jsonl | paste -sd,) --out \$X/pilot2/per_unit.jsonl 2>&1 | tail -1; cd \$X; python code/ana118p2.py pilot/per_unit.jsonl,pilot2/per_unit.jsonl items/pilot118.json \"pilot/timing_*,pilot2/timing_*\" ana118p2.json > ana118p2.txt 2>&1; tail -3 ana118p2.txt'"
mkdir -p $X/results/gs15/pilot2
rsync -a --exclude 'e67_*' --exclude '*_pm.jsonl' -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/pilot2/ $X/results/gs15/pilot2/
rsync -a -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/ana118p2.json gs02-gs15:/SSD/actquant_rloop/E-0118/ana118p2.txt $X/results/gs15/
rsync -a -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/logs/ $X/results/gs15/logs/
$SSH "grep 'E-0118-p2-g' /SSD/actquant_rloop/E-0118/jobs.jsonl | grep '\"end\"'" | while read -r l; do grep -qF "$l" $X/jobs.jsonl || echo "$l" >> $X/jobs.jsonl; done
echo "[post118p2] done $(date -Is)"
python3 $X/code/tab118p2.py $X/results/gs15/ana118p2.json > $X/results/probes/p2_tables.md && echo "[post118p2] tables -> results/probes/p2_tables.md"
$SSH "docker exec aqrl_main bash -c 'cd /SSD/actquant_rloop/E-0118 && rm -rf triton vllm_cache pilot2/e67_* smokeC/e67_* s32dbg/e67_*'" && echo "[post118p2] gs15 caches / kernel-plan copies removed"
