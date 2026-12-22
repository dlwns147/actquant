#!/bin/bash
# run190m.sh K ARM...: replicate seed K of the 88 MATH items for EE | RSR | DBR | F3, each with the driver and settings of its first run (run187ex.sh, run190s2.sh, run190s3.sh, runj.sh). cwd E-0190; out/m/ARM_K.jsonl
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/m; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; K=$1; shift; HX=/SSD/actquant_rloop/E-0183/plans/HX1017.pt; DB=/SSD/actquant_rloop/E-0189/plans/DB7.pt; [ "$E170_DM" = 1 ] || exit 2
export E93_MF=88 E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_190m
for A in "$@"; do S=specs/m${A}_$K.json; O=out/m/${A}_$K.jsonl; L=logs/m_${A}_$K.log
  case $A in
    EE) E168_PLAN=$HX python -u /SSD/actquant_rloop/E-0187/code/br185.py --spec $S --out $O > $L 2>&1;;
    RSR) E168_PLAN=$HX python -u $C/br190.py --spec $S --out $O > $L 2>&1;;
    DBR) E168_PLAN=$DB python -u $C/br190.py --spec $S --out $O > $L 2>&1;;
    F3) E168_PLAN=$DB E190_KV=U3 E190_ARM=fp16 E170_DM=0 python -u $C/brj190.py --spec $S --out $O > $L 2>&1;;
    *) exit 2;; esac || { tail -n 15 $L; exit 1; }
  echo "$A $K ok"; done
