#!/bin/bash
# run194t70t.sh S SEED SPEC...: step 70 size-matched, mix70t.py. S = 0 | 1 | rand | rand:L (sign held for blocks of L writes), or map:NAME[:L] for the per-head map specs/NAME.npz (array s [24, 32] of 0 | 1 | 2); specs/SPEC.json as in run194t70.sh
# -> E-0191/out/f/t70t_{S}b{L}_SEED_SPEC.jsonl (+ .res.npz, .cmp.npz, .rsr.npz)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0; IFS=: read -r a b c <<< "$1"
case $a in map) T=$b; export E194_SMAP=specs/$b.npz E194_BLOCK=${c:-1}; [ -f $E194_SMAP ] || exit 4;; 0|1|rand) T=$a; export E194_S=$a E194_BLOCK=${b:-1};; *) exit 3;; esac; export E194_SEED=$2; shift 2
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t70t_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU
for j in "$@"; do S=specs/$j.json; n=t70t_${T}b${E194_BLOCK}_${E194_SEED}_$j; L=logs/f_$n.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/mix70t.py --spec $S --out out/f/$n.jsonl > $L 2>&1 && { grep "^\[mix70t\]\|^\[cmp191\]" $L | cut -c1-500; echo "$n ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$n FAIL"; }; done; exit $rc
