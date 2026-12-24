#!/bin/bash
# run194t70.sh S SEED SPEC...: step 70 / 71, mix70.py with S = 0 | 1 | rand, or S = map:NAME for the per-head map specs/NAME.npz (array s [24, 32] of 0 | 1 | 2), on specs/SPEC.json (step 68's, e.g. t68_KA_0) -> E-0191/out/f/t70_S_SEED_SPEC.jsonl (+ .res.npz)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0; T=${1#map:}; case $1 in map:*) export E194_SMAP=specs/$T.npz; [ -f $E194_SMAP ] || exit 4;; *) export E194_S=$1;; esac; export E194_SEED=$2; shift 2
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t70_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU
for j in "$@"; do S=specs/$j.json; n=t70_${T}_${E194_SEED}_$j; L=logs/f_$n.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/mix70.py --spec $S --out out/f/$n.jsonl > $L 2>&1 && { grep "^\[mix70\]\|^\[cmp191\]" $L | cut -c1-400; echo "$n ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$n FAIL"; }; done; exit $rc
