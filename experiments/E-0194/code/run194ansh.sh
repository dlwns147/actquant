#!/bin/bash
# run194ansh.sh DB|EG|HC: step 50 (mk194h.py) -> E-0194/b/ansH_X.jsonl; settings of run194bx.sh
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; S=specs/ansH_$1.json; L=logs/ansH_$1.log
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194h E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
case $1 in DB|EG) P=$C/E-0194/code/rcmp194b.py; export E168_PLAN=$A/E-0189/plans/DB7.pt E191_CMP=DB7_u2;; HC*) P=$C/E-0191/code/cmp191.py; export E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2;; *) exit 3;; esac
python -u $P --spec $S --out $A/E-0194/b/ansH_$1.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "cmp19[14]\]\|br190\] done" $L | cut -c1-400; echo ok
