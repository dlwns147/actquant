#!/bin/bash
# run194ans.sh I: step 43, spec E-0191/specs/ansF1_I.json, plan F1 -> E-0194/b/ansF1_I.jsonl
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/ans; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; [ "$E170_DM" = 1 ] || exit 2
export E168_PLAN=/SSD/actquant_rloop/E-0194/F1.pt E190_LAM=32 E190_EPS=0.2 TRITON_CACHE_DIR=/tmp/triton_194ans
for x in $1; do S=/SSD/actquant_rloop/E-0191/specs/ansF1_$x.json; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))"); python -u $C/br190.py --spec $S --out /SSD/actquant_rloop/E-0194/b/ansF1_$x.jsonl > /SSD/actquant_rloop/E-0191/logs/ansF1_$x.log 2>&1 || { tail -n 15 /SSD/actquant_rloop/E-0191/logs/ansF1_$x.log; exit 1; }; echo "$x ok"; done
