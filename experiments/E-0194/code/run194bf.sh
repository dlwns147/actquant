#!/bin/bash
# run194bf.sh NAME CHUNK: step 40, benchmark (88 MATH + 546 ZebraLogic), plan E-0194/NAME.pt in the uncured codec; settings of the record RSR (br190.py, E190_LAM 32, E190_EPS .2) -> E-0194/b/NAME_CHUNK.jsonl
set -u; A=/SSD/actquant_rloop; cd $A/E-0190; O=$A/E-0194/b; [ "$E170_DM" = 1 ] || exit 2; S=$A/E-0191/specs/b$1_$2.json; L=$A/E-0191/logs/b$1_$2.log
export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))") TRITON_CACHE_DIR=/tmp/triton_194bf E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0194/$1.pt
python -u $A/work/rloop/experiments/E-0190/code/br190.py --spec $S --out $O/$1_$2.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep -a "^\[br190\] [rb]" $L | grep -v "\] row " | cut -c1-250; echo ok
