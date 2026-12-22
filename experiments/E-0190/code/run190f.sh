#!/bin/bash
# run190f.sh: long forced replay (cwd /SSD/actquant_rloop/E-0190): smoke, then both batches one after the other
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/f; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; export E93_MF=48 E190_LAM=32 E190_EPS=0.2
for s in smoke HX EX; do python -u $C/br190b.py --spec specs/f_$s.json --out out/f/f_$s.jsonl > logs/f_$s.log 2>&1 || { tail -15 logs/f_$s.log; exit 1; }; echo "$s ok"; done
python3 $C/score190f.py results/forced_smoke.json out/f/f_smoke.jsonl; python3 $C/score190f.py results/forced.json out/f/f_HX.jsonl out/f/f_EX.jsonl
