#!/bin/bash
# run190s3.sh CHUNK...: stage 3, plan DB7, arms DBR (quad + RSR) and DBQ (quad), both on every chunk. cwd E-0190; output out/s3/ARM_CHUNK.jsonl
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/s3; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; export E168_PLAN=/SSD/actquant_rloop/E-0189/plans/DB7.pt TRITON_CACHE_DIR=/tmp/triton_190s3; [ "$E170_DM" = 1 ] || exit 2
for c in "$@"; do for A in DBR DBQ; do S=specs/s3${A}_$c.json; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
  E190_LAM=32 python -u $C/br190.py --spec $S --out out/s3/${A}_$c.jsonl > logs/s3_${A}_$c.log 2>&1 || { tail -15 logs/s3_${A}_$c.log; exit 1; }
  grep -a "^\[br190\] [rb]" logs/s3_${A}_$c.log | grep -v "\] row "; echo "$A $c ok"; done; done
