#!/bin/bash
# E-0091 fix round 7 smoke: r5_smoke items (2 html_2k + 2 countdown_0.5k) x fp16 (engine93 fp) / w4kv4 / w4kv2 (engine93s), cap 768 (smoke only). GPU $1. raw -> raw7_smoke
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
O=/SSD/actquant_rloop/E-0091/raw7_smoke
bash code/job.sh E-0091-r7-smoke-g$1 $1 dense6 "rc=0; for x in fp16 w4kv4 w4kv2; do timeout 1500 python -u \$E91/code/run91d.py --arm \$x --out $O --sel smoke --cap_override 768 --mem_gib 88 || rc=1; done; (exit \$rc)"
