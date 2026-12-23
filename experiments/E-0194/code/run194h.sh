#!/bin/bash
# run194h.sh ARM_W...: step 1d, specs/h_ARM_W.json (ARM RSR | DBR | F3, W lo | hi) with the driver and settings of each arm's own recorded run (E-0193 run193d.sh; DBR = E-0190 run190m.sh)
set -u; cd /SSD/actquant_rloop/E-0193; [ "$E170_DM" = 1 ] || exit 2; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; HX=/SSD/actquant_rloop/E-0183/plans/HX1017.pt; DB=/SSD/actquant_rloop/E-0189/plans/DB7.pt
export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_194h
for X in "$@"; do A=${X%_*}; S=specs/h_$X.json; O=out/h_$X.jsonl; L=logs/h_$X.log; export E93_MF=$(python3 -c "import json;print(min(240,len(json.load(open('$S'))['rows'])))")
case $A in
  RSR) E168_PLAN=$HX python -u $C/br190.py --spec $S --out $O > $L 2>&1;;
  DBR) E168_PLAN=$DB python -u $C/br190.py --spec $S --out $O > $L 2>&1;;
  F3) E168_PLAN=$DB E190_KV=U3 E190_ARM=fp16 E170_DM=0 python -u $C/brj190.py --spec $S --out $O > $L 2>&1;;
  *) exit 2;; esac || { tail -n 15 $L | cut -c1-600; exit 1; }
echo "$X ok"; done
