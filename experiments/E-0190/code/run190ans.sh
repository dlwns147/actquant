#!/bin/bash
# run190ans.sh I: answer-phase rescue, spec ans_I (HG7 + RSR, KV 3 bit); smoke first. cwd E-0190; out/ans/ans_I.jsonl
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/ans; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; [ "$E170_DM" = 1 ] || exit 2
export E168_PLAN=/SSD/actquant_rloop/E-0190/plans/HG7.pt E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_190ans
for x in smoke $1; do S=specs/ans_$x.json; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))"); python -u $C/br190.py --spec $S --out out/ans/ans_${x}_$1.jsonl > logs/ans_${x}_$1.log 2>&1 || { tail -n 15 logs/ans_${x}_$1.log; exit 1; }; echo "$x ok"; done
