#!/bin/bash
# run194b85.sh SPEC...: step 85 (rcmp85.py): d85_H_i (widths HX1017), d85_A_i, d85_smoke (widths A2) -> E-0194/b/SPEC.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; mkdir -p $O logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194b85_${CUDA_VISIBLE_DEVICES:-0}
for j in "$@"; do case $j in d85_H_*) export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2;; d85_*) export E168_PLAN=$A/E-0194/A2.pt E191_CMP=A2;; *) exit 3;; esac
S=specs/$j.json; L=logs/$j.log; o=$O/$j.jsonl; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/rcmp85.py --spec $S --out $o > $L 2>&1 && { grep "^\[rcmp194\]" $L | cut -c1-300; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
