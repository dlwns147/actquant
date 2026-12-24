#!/bin/bash
# run194anss.sh (= run194ansr2.sh, plans of step 59) GU|GD|RU|RD|A2: mk194s.py -> E-0194/b/ansR_X.jsonl
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; S=specs/ansR_$1.json; L=logs/ansR_$1.log
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194r E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
case $1 in GU|GD|RU|RD|A2) export E168_PLAN=$A/E-0194/$1.pt E191_CMP=$1;; *) exit 3;; esac
python -u $C/E-0191/code/cmp191.py --spec $S --out $A/E-0194/b/ansR_$1.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "cmp191\]\|br190\] done" $L | cut -c1-400; echo ok
