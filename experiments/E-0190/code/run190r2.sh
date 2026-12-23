#!/bin/bash
# run190r2.sh ITEM...: DB7 + quad + RSR at KV 2 bit (brj190.py, settings of runj_b.sh R2). ITEM = c07 (634-item chunk 07 -> out/j/R2_07.jsonl) | m1 (MATH replicate seed 1 -> out/m/R2_1.jsonl). cwd E-0190
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/j out/m; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; [ "$E170_DM" = 1 ] || exit 2
export E168_PLAN=/SSD/actquant_rloop/E-0189/plans/DB7.pt TRITON_CACHE_DIR=/tmp/triton_190r2 E190_KV=U2 E190_LAM=32 E190_ARM=rsr
for x in "$@"; do i=${x:1}; case $x in c*) S=specs/jR2_$i.json; O=out/j/R2_$i.jsonl;; m*) S=specs/mR2_$i.json; O=out/m/R2_$i.jsonl;; *) exit 2;; esac
  export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))"); python -u $C/brj190.py --spec $S --out $O > logs/r2_$x.log 2>&1 || { tail -n 15 logs/r2_$x.log; exit 1; }; echo "$x ok"; done
