#!/bin/bash
# run194anst.sh ARM K: step 60 (mk194t2.py, lin191.py): exact state + one part of the law, forced -> E-0194/b/ansT_ARM_K.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; S=specs/ansT_$2.json; L=logs/ansT_$1_$2.log
export E191_LIN=$1 E190_LAM=32 E190_EPS=0.2 E191_RSR=0 E168_PLAN=$A/E-0183/plans/HX1017.pt PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194q E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0191/code/lin191.py --spec $S --out $A/E-0194/b/ansT_$1_$2.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "lin191\]\|br190\] done" $L | cut -c1-400; echo ok
