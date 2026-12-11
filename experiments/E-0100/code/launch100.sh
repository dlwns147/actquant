#!/bin/bash
# E-0100 rev 3 launch: 8 detached Slurm jobs (RTXPro6000, 1 GPU each) = arms R K S Sb x parts e90 new200, cap 32,768, B = largest that fits (<= 200 items), Tmax 34,304 for every arm.
# gs15 had no free GPU at build time (all 8 held by E-0098 chains / other users), so the Slurm RTXPro6000 pool is used (prereg Where: gs15 first, then Slurm RTXPro6000).
# Rows resume by item id: rerunning a job with the same --name continues its file. Raw: /SSD/actquant_rloop/E-0100/raw/<arm>_<part>.jsonl (host /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0100/raw).
set -eu
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0100
X=/SSD/actquant_rloop/work/rloop/experiments; N200=$X/E-0097/results/items/new200.json
for a in S Sb R K; do                     # slowest (state codecs) first
  for p in e90 new200; do
    it=""; [ $p = new200 ] && it="--items $N200"
    bash code/sjob.sh E-0100-$a-$p rtx "python -u $X/E-0100/code/run100.py --row $a --name ${a}_$p --out /SSD/actquant_rloop/E-0100/raw --sel all $it"
  done
done
