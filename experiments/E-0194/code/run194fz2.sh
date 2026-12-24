#!/bin/bash
# run194fz2.sh ARM K: step 62, the one candidate on the 546 never-used puzzles (= run194fz.sh, compensated maps). A2u = static A2; F1u = thinking half of SW (its answers are thrown away, the switch follows)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; mkdir -p $A/E-0194/b $A/E-0191/logs; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; S=specs/bfz_$1_$2.json; L=logs/bfz_$1_$2.log
case $1 in A2u) export E168_PLAN=$A/E-0194/A2.pt E191_CMP=A2;; F1u) export E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u;; *) exit 3;; esac
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194fz_${CUDA_VISIBLE_DEVICES:-0} E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0191/code/cmp191.py --spec $S --out $A/E-0194/b/bfz_$1_$2.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "cmp191\]" $L | cut -c1-300; echo ok
