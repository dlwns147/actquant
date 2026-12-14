#!/bin/bash
# E-0121 p1 helper loop (disp121b) (kit.sh bg): one disp121 poll every 120 s (one printed line per poll) until the finisher has run.
cd /login2-data/leesangjun/SJ/actquant/rloop
while true; do
  python3 experiments/E-0121/code/disp121b.py 2>&1 | tail -3
  python3 -c "import json,sys; sys.exit(0 if json.load(open('experiments/E-0121/results/disp121_state.json')).get('final') else 1)" 2>/dev/null && { echo "[disp121bloop] final done $(date)"; break; }
  sleep 120
done
