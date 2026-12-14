#!/bin/bash
# E-0121 p1 finisher (login node, light): analysis + tables of the grid, copy small results (rows stay on /data-store1), timings.
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121; cd $X
mkdir -p results/grid results/anchors results/ka results/probes
PU=$(ls $A/grid/m*/pu_*.jsonl | paste -s -d,)
python3 code/ana121.py "$PU" items/pilot118.json "$A/grid/m*/timing_*.jsonl" results/grid/ana121.json > results/grid/ana121.txt 2>&1 && python3 code/tab121.py results/grid/ana121.json > results/probes/p1_tables.md
cp $A/grid/m*/pu_*.jsonl results/grid/ 2>/dev/null; for m in 96 128 160; do mkdir -p results/grid/logs_m$m; cp $A/grid/m$m/logs/*.log results/grid/logs_m$m/ 2>/dev/null; cp $A/grid/m$m/timing_*.jsonl results/grid/logs_m$m/ 2>/dev/null; done
rsync -a --exclude '*.pt' --exclude 'e67_*' $A/anchors/ results/anchors/ 2>/dev/null; cp $A/anchors/kvcal121.pt $A/anchors/joint121_plans/*.pt results/anchors/ 2>/dev/null
rsync -a --exclude 'e67_*' --exclude '*_pm.jsonl' $A/ka/ results/ka/ 2>/dev/null; cp $A/plans/kv_mix*.json results/plans/ 2>/dev/null
echo "final121 done: $(wc -l < results/probes/p1_tables.md) table lines"
