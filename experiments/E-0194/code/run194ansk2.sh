#!/bin/bash
# run194ansk.sh A1|F1u|HC: step 51, step 43's R0 rows (specs/ansK_ARM.json) read and answered by another 7 MB codec -> E-0194/b/ansK_ARM.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; S=specs/ansK_$1.json; L=logs/ansK_$1.log
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194k E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
case $1 in A1u*) P=$C/E-0191/code/cmp191.py; export E168_PLAN=$A/E-0194/A1.pt E191_CMP=A1u;; A1*) P=$C/E-0190/code/br190.py; export E168_PLAN=$A/E-0194/A1.pt;; F1u*) P=$C/E-0191/code/cmp191.py; export E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u;; HC*) P=$C/E-0191/code/cmp191.py; export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2;; *) exit 3;; esac
python -u $P --spec $S --out $A/E-0194/b/ansK_$1.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "cmp191\]\|br190\] done" $L | cut -c1-400; echo ok
