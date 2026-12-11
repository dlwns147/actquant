#!/bin/bash
# p2 arm kv4norot: two shards (positions j % 2 == k of items.json) on GPUs 2 and 4, resume-safe (re-run continues by item id), timeout 3 h each (2 x 3 = 6 GPU-h cap).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0096 || exit 1
O=/SSD/actquant_rloop/E-0096/p2/raw; mkdir -p $O
for k in 0 1; do G=$((2 + 2*k)); bash code/job.sh E-0096-p2-s$k $G "PYTHONPATH=\$E96/code/p2:\$PYTHONPATH timeout 10800 python -u \$E96/code/p2/run96p2.py --arm kv4 --out $O --sel all --mem_gib 88 --shard $k/2 --tag _s$k"; done
