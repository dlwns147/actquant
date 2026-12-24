#!/bin/bash
# run194t71g.sh (= run194t71.sh, G1 on the t69_J1 specs: same rows, plan HX1017) JOB...: step 71, JOB = ARM_k; mix70.py with a per-head map in layers 8-15 (specs t68_K1_k). C1, C2 = F1u with 76 / 180 heads freed, G1 = HC with the same 76 freed -> E-0191/out/f/t71_JOB.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t70_${CUDA_VISIBLE_DEVICES:-0} E194_SEED=0
for j in "$@"; do case $j in C1_*) M=C1;; C2_*) M=C2;; G1_*) M=C1;; *) exit 3;; esac; case $j in C*) export E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU;; G*) export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 E191_LIN=HU;; esac
export E194_SMAP=specs/t71_$M.npz; [ -f $E194_SMAP ] || exit 4; case $j in G*) S=specs/t69_J1_${j#*_}.json;; *) S=specs/t68_K1_${j#*_}.json;; esac; L=logs/f_t71_$j.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/mix70.py --spec $S --out out/f/t71_$j.jsonl > $L 2>&1 && { grep "^\[mix70\]\|^\[cmp191\]" $L | cut -c1-400; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
