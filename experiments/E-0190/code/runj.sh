#!/bin/bash
# runj.sh TAG CHUNK...: TAG F2 / F3 (FP16 state, KV 2 / 3 bit) | R2 (DB7 + quad + RSR, KV 2 bit) | RH2 (HX1017 + quad + RSR, KV 2 bit); the plan follows the tag and is checked against the spec. cwd E-0190
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/j; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; T=$1; shift
P=/SSD/actquant_rloop/E-0189/plans/DB7.pt; case $T in RH*) P=/SSD/actquant_rloop/E-0183/plans/HX1017.pt;; esac; export E168_PLAN=$P TRITON_CACHE_DIR=/tmp/triton_190j E190_KV=U${T: -1} E190_LAM=32
case $T in F*) export E190_ARM=fp16 E170_DM=0;; R*) export E190_ARM=rsr; [ "$E170_DM" = 1 ] || exit 2;; *) exit 2;; esac
for c in "$@"; do S=specs/j${T}_$c.json; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
  python -u $C/brj190.py --spec $S --out out/j/${T}_$c.jsonl > logs/j_${T}_$c.log 2>&1 || { tail -15 logs/j_${T}_$c.log; exit 1; }; grep -a "^\[brj190\]\|need\|peak" logs/j_${T}_$c.log; echo "$T $c ok"; done
