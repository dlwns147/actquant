#!/bin/bash
# E-0091 rev 6 smoke: r5_smoke items (2 html_2k + 2 countdown_0.5k, never in a cell) x dense uniform arms on engine93, decode cap 768 (smoke only).
# GPU $1: fp16; GPU $2: w4kv4 then w4kv2.   raw -> /SSD/actquant_rloop/E-0091/raw6_smoke
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
O=/SSD/actquant_rloop/E-0091/raw6_smoke
bash code/job.sh E-0091-r6-smoke-g$1 $1 dense6 "timeout 1500 python -u \$E91/code/run91d.py --arm fp16 --out $O --sel smoke --cap_override 768 --mem_gib 88"
bash code/job.sh E-0091-r6-smoke-g$2 $2 dense6 "rc=0; for x in w4kv4 w4kv2; do timeout 1500 python -u \$E91/code/run91d.py --arm \$x --out $O --sel smoke --cap_override 768 --mem_gib 88 || rc=1; done; (exit \$rc)"
