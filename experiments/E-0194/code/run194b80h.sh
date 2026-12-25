#!/bin/bash
# run194b80h.sh SPEC... (= run194b80.sh on HX1017's widths): step 80 control HCF + compensation + extra forgetting while thinking (rcmp78.py): specs/bA2F_00.json or e35_A2F_c0.json etc. -> E-0194/b/NAME.jsonl (bA2F_00 -> A2F_00)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194b80_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2
for j in "$@"; do S=specs/$j.json; L=logs/$j.log; o=$O/${j#b}.jsonl; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/rcmp78.py --spec $S --out $o > $L 2>&1 && { grep "^\[rcmp194\]" $L | cut -c1-300; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
