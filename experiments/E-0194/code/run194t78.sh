#!/bin/bash
# run194t78.sh JOB...: step 78, JOB = ARM_k (A2F, A2H, A2P: widths A2 + its compensation; HCF: HX1017 + its compensation) or smoke; extra forgetting while thinking (rcmp78.py) -> E-0191/out/f/t78_JOB.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t78_${CUDA_VISIBLE_DEVICES:-0}
for j in "$@"; do case $j in HCF*) export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2;; *) export E168_PLAN=$A/E-0194/A2.pt E191_CMP=A2;; esac
S=specs/t78_$j.json; L=logs/f_t78_$j.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/rcmp78.py --spec $S --out out/f/t78_$j.jsonl > $L 2>&1 && { grep "^\[rcmp194\]\|^\[cmp191\]" $L | cut -c1-300; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
