#!/bin/bash
# run194t72.sh ARM...: step 72, never-used large puzzles, specs/t72_ARM.json, maps of step 71 (C1, C2 = F1u; G1 = HC with the 76) -> E-0191/out/f/t72_ARM.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t70_${CUDA_VISIBLE_DEVICES:-0} E194_SEED=0
for j in "$@"; do case $j in C1) M=C1;; C2) M=C2;; G1) M=C1;; *) exit 3;; esac; case $j in C*) export E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU;; G*) export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 E191_LIN=HU;; esac
export E194_SMAP=specs/t71_$M.npz; [ -f $E194_SMAP ] || exit 4; S=specs/t72_$j.json; L=logs/f_t72_$j.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/mix70.py --spec $S --out out/f/t72_$j.jsonl > $L 2>&1 && { grep "^\[mix70\]\|^\[cmp191\]" $L | cut -c1-400; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
