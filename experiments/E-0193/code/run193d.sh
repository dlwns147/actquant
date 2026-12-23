#!/bin/bash
# run193d.sh RSR|RH2|F3: forced close on recorded MATH texts (specs/d_ARM.json), each arm with the driver and settings of its own recorded run (E-0190 run190m.sh, run190m2.sh)
set -u; cd /SSD/actquant_rloop/E-0193; [ "$E170_DM" = 1 ] || exit 2; A=$1; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; HX=/SSD/actquant_rloop/E-0183/plans/HX1017.pt
export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_193d E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/d_$A.json'))['rows']))"); S=specs/d_$A.json; O=out/d_$A.jsonl; L=logs/d_$A.log
case $A in
  RSR) E168_PLAN=$HX python -u $C/br190.py --spec $S --out $O > $L 2>&1;;
  RH2) E168_PLAN=$HX E190_KV=U2 E190_ARM=rsr python -u $C/brj190.py --spec $S --out $O > $L 2>&1;;
  F3) E168_PLAN=/SSD/actquant_rloop/E-0189/plans/DB7.pt E190_KV=U3 E190_ARM=fp16 E170_DM=0 python -u $C/brj190.py --spec $S --out $O > $L 2>&1;;
  *) exit 2;; esac || { tail -n 15 $L | cut -c1-600; exit 1; }
echo "$A ok"
