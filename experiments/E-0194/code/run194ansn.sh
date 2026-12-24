#!/bin/bash
# run194ansn.sh K: step 56 (mk194n.py, lin194h.py): exact state + F1's measured loss of old content (LF1a), free answer -> E-0194/b/ansN_K.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; S=specs/ansN_$1.json; L=logs/ansN_$1.log
export E191_LIN=LF1a E190_LAM=32 E190_EPS=0.2 E191_RSR=0 E168_PLAN=$A/E-0183/plans/HX1017.pt PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194n E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/lin194h.py --spec $S --out $A/E-0194/b/ansN_$1.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "lin194h\]\|br190\] done" $L | cut -c1-400; echo ok
