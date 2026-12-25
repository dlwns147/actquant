#!/bin/bash
# run194t79c.sh JOB...: step 79 as corrected, JOB = FD_k (slow heads of 8-15 at the noise of HX1017's width) | FC_k (control: fast two-bit heads) | smokec; F1u, mix79.py
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t79_${CUDA_VISIBLE_DEVICES:-0} E194_SEED=0
for j in "$@"; do case $j in smokec) M=FD; S=specs/t79_smokec.json;; FD_*|FC_*) M=${j%_*}; S=specs/t68_K1_${j#*_}.json;; *) exit 3;; esac; export E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU
export E194_SMAP=specs/t79_$M.npz; [ -f $E194_SMAP ] || exit 4; L=logs/f_t79_$j.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/mix79.py --spec $S --out out/f/t79_$j.jsonl > $L 2>&1 && { grep "^\[mix70\]\|^\[cmp191\]" $L | cut -c1-500; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
