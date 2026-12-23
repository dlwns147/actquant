#!/bin/bash
# run191x.sh NAME...: deployed HX1017 + RSR on specs/NAME.json (step 14 handover) -> out/ho/NAME.jsonl
set -u; cd /SSD/actquant_rloop/E-0191; mkdir -p out/ho logs; C=/SSD/actquant_rloop/work/rloop/experiments; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_191x E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt
for x in "$@"; do export E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/$x.json'))['rows']))"); python -u $C/E-0190/code/br190.py --spec specs/$x.json --out out/ho/$x.jsonl > logs/h_$x.log 2>&1 || { tail -n 15 logs/h_$x.log | cut -c1-500; exit 1; }; grep -a "done {" logs/h_$x.log | cut -c1-200; echo "$x ok"; done
