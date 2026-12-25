#!/bin/bash
# run194t74.sh = run194t73b.sh on the texts of the exact state (step 74 b); COND...: step 73, forced texts, mix70.py; F1u widths: Fc codec, C1, C2, K1; HX1017 widths: Hc codec, G1, J1 -> E-0191/out/f/t74_COND.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t70_${CUDA_VISIBLE_DEVICES:-0} E194_SEED=0
for j in "$@"; do case $j in Fc|Hc) M=t73_A1;; C1|G1) M=t71_C1;; C2) M=t71_C2;; K1|J1) M=t73_K0;; *) exit 3;; esac; case $j in Fc|C1|C2|K1) S=t74_F; export E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU;; *) S=t74_H; export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 E191_LIN=HU;; esac
export E194_SMAP=specs/$M.npz; [ -f $E194_SMAP ] || exit 4; S=specs/$S.json; L=logs/f_t74_$j.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/mix73.py --spec $S --out out/f/t74_$j.jsonl --stat-from 100000 > $L 2>&1 && { grep "^\[mix7[03]\]" $L | cut -c1-300; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
