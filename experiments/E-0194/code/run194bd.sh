#!/bin/bash
# run194bd.sh CHUNK: step 28, benchmark, DB7 7 MB + the forgetting of the 22 heads (res194.py, array D22); settings of the record RSR (E190_LAM 32, E190_EPS .2) -> E-0194/b/D22_CHUNK.jsonl
set -u; A=/SSD/actquant_rloop; cd $A/E-0190; O=$A/E-0194/b; mkdir -p $O; [ "$E170_DM" = 1 ] || exit 2; S=$A/E-0191/specs/bD22_$1.json; L=$A/E-0191/logs/bD22_$1.log
export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))") TRITON_CACHE_DIR=/tmp/triton_194bd E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0189/plans/DB7.pt
python -u $A/work/rloop/experiments/E-0194/code/res194.py --spec $S --out $O/D22_$1.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "res194\]" $L | cut -c1-250; echo ok
