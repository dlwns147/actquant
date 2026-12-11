#!/bin/bash
# wait until E-0022 is no longer running, then ask main to re-scan and restart the engine when it has no child calls
cd /login2-data/leesangjun/SJ/actquant/rloop
while python3 -m rloop queue list 2>/dev/null | grep -q 'E-0022  running'; do sleep 120; done
P=$(python3 -c "import json;print(json.load(open('process/engine.json'))['pid'])")
while [ -n "$(ps --ppid $P -o pid=)" ]; do sleep 20; done
kill $P; while kill -0 $P 2>/dev/null; do sleep 2; done
python3 -m rloop scout "PI proxy 12-04: breadth too low; split at least four independent theory-derived search-metric / search-method gaps into threads (see directives 2026-12-04 08:15)."
nohup python3 -u -m rloop cycle --max-iters 100000 > process/run_cycle_$(date +%m%d%H%M).log 2>&1 &
echo "- $(date '+%Y-%m-%d %H:%M'): after E-0022 left running: scout requested (breadth >= 4 threads) and engine restarted." >> process/CHANGELOG.md
sleep 60; tail -5 $(ls -t process/run_cycle_*.log | head -1)
