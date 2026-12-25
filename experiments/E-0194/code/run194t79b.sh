#!/bin/bash
# run194t79b.sh JOB (= run194t79.sh, HN on the HX1017 specs t69_J1_k)...: step 79, JOB = ARM_k; mix79.py, residual of the slow heads of layers 8-15 scaled to the other plan's noise size, widths, scales and mean law unchanged; HN = HC at F1's noise, FQ = F1u at HX1017's (specs t68_K1_k); smoke = HN on 6 rows -> E-0191/out/f/t79_JOB.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; mkdir -p out/f logs; rc=0
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t79_${CUDA_VISIBLE_DEVICES:-0} E194_SEED=0
for j in "$@"; do case $j in smoke) M=HN; S=specs/t79_smoke.json;; HN_*) M=HN; S=specs/t69_J1_${j#*_}.json;; FQ_*) M=FQ; S=specs/t68_K1_${j#*_}.json;; *) exit 3;; esac; case $M in FQ) export E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU;; HN) export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 E191_LIN=HU;; esac
export E194_SMAP=specs/t79_$M.npz; [ -f $E194_SMAP ] || exit 4; L=logs/f_t79_$j.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/mix79.py --spec $S --out out/f/t79_$j.jsonl > $L 2>&1 && { grep "^\[mix70\]\|^\[cmp191\]" $L | cut -c1-500; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
