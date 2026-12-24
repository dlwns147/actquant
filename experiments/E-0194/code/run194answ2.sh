#!/bin/bash
# run194answ2.sh NAME: = run194answ.sh normal mode for specs/ansW_NAME.json (NAME = F1u2_07, bfz_F1u_00 ...) -> E-0194/b/ansW_NAME.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; K=${1:?NAME}; S=specs/ansW_$K.json; L=logs/ansW_$K.log
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194k_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E194_COPY=0 E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2
export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))"); python -u $C/E-0194/code/sw194.py --spec $S --out $A/E-0194/b/ansW_$K.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; echo FAIL; exit 1; }; grep "sw194\]\|cmp191\]\|br185\] done" $L | grep -v "\] row " | cut -c1-400; echo ok
