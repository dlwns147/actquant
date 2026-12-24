#!/bin/bash
# run194t69.sh JOB...: step 69, JOB = ARM_k; mix68.py: HC real codec, exact state + law HU in the layers of the spec -> E-0191/out/f/t69_JOB.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t69_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 E191_LIN=HU
for j in "$@"; do S=specs/t69_$j.json; L=logs/f_t69_$j.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/mix68.py --spec $S --out out/f/t69_$j.jsonl > $L 2>&1 && { grep "^\[mix68\]\|^\[cmp191\]" $L | cut -c1-250; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
