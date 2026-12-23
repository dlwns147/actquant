#!/bin/bash
set -u; cd /SSD/actquant_rloop/E-0193; [ "$E170_DM" = 1 ] || exit 2; export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_193 E93_MF=4 E193_UNTIL='[768,768,1024,1024,1152,1152,1280,1280]'
python -u /SSD/actquant_rloop/work/rloop/experiments/E-0193/code/chk193.py --spec specs/smoke.json --out out/chk.jsonl > logs/chk.log 2>&1 || { tail -n 20 logs/chk.log | cut -c1-600; exit 1; }; grep chk193 logs/chk.log | tail -n 6
