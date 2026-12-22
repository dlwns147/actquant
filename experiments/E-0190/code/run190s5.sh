#!/bin/bash
# run190s5.sh PLAN CHUNK...: stage 5 verdict arm = PLAN + quad + RSR, KV 3 bit (as DBR in run190s3.sh). cwd E-0190; output out/s5/PLAN_CHUNK.jsonl
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/s5; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; A=$1; shift; export E168_PLAN=/SSD/actquant_rloop/E-0190/plans/$A.pt TRITON_CACHE_DIR=/tmp/triton_190s5; [ "$E170_DM" = 1 ] || exit 2
for c in "$@"; do S=specs/s${A}_$c.json; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
  E190_LAM=32 python -u $C/br190.py --spec $S --out out/s5/${A}_$c.jsonl > logs/s5_${A}_$c.log 2>&1 || { tail -n 15 logs/s5_${A}_$c.log; exit 1; }
  echo "$A $c ok"; done
