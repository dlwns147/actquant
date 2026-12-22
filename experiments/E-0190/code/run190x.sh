#!/bin/bash
# run190x.sh PLAN...: attempt 2 falsifier: PLAN + quad + RSR on the 18 long forced texts (6,144 tokens), KL per token to the plan's own exact decode state (rows EX). cwd E-0190; plans/PLAN.pt, specs/x_PLAN.json; out/x/x_PLAN.jsonl
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/x; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; export E93_MF=36 E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_190x; [ "$E170_DM" = 1 ] || exit 2
for p in "$@"; do export E168_PLAN=/SSD/actquant_rloop/E-0190/plans/$p.pt; [ $p = DB7 ] && E168_PLAN=/SSD/actquant_rloop/E-0189/plans/DB7.pt; [ $p = HX1017 ] && E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt
  python -u $C/br190.py --spec specs/x_$p.json --out out/x/x_$p.jsonl > logs/x_$p.log 2>&1 || { tail -n 15 logs/x_$p.log; exit 1; }; echo "$p ok"; done
