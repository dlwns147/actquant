#!/bin/bash
# run194ansm.sh K: step 55 (mk194m.py, lin194b.py): exact state + F1's measured loss of old content (LF1a), forced -> E-0194/b/ansM_K.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; S=specs/ansM_$1.json; L=logs/ansM_$1.log
export E191_LIN=LF1a E190_LAM=32 E190_EPS=0.2 E191_RSR=0 E168_PLAN=$A/E-0183/plans/HX1017.pt PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194m E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/lin194b.py --spec $S --out $A/E-0194/b/ansM_$1.jsonl --stat-from 2000 > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "lin194b\]\|br190\] done" $L | cut -c1-400; echo ok
