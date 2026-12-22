#!/bin/bash
# run190m2.sh K ARM...: F2 | RH2 on replicate seed K of the 88 MATH items, settings of runj_b.sh. cwd E-0190; out/m/ARM_K.jsonl
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/m; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; K=$1; shift; [ "$E170_DM" = 1 ] || exit 2
export E93_MF=88 E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_190m2 E190_KV=U2
for A in "$@"; do S=specs/m${A}_$K.json; O=out/m/${A}_$K.jsonl; L=logs/m_${A}_$K.log
  case $A in
    F2) E168_PLAN=/SSD/actquant_rloop/E-0189/plans/DB7.pt E190_ARM=fp16 E170_DM=0 python -u $C/brj190.py --spec $S --out $O > $L 2>&1;;
    RH2) E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E190_ARM=rsr python -u $C/brj190.py --spec $S --out $O > $L 2>&1;;
    *) exit 2;; esac || { tail -n 15 $L; exit 1; }
  echo "$A $K ok"; done
