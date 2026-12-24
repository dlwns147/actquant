#!/bin/bash
# run194bh.sh CHUNK: step 26, benchmark (88 MATH + 546 ZebraLogic), HX1017 7 MB + forgetting in the 77 slowest heads (res194b.py, array HF); settings of the record RSR (E190_LAM 32, E190_EPS .2) -> E-0194/b/HF_CHUNK.jsonl
set -u; A=/SSD/actquant_rloop; cd $A/E-0190; O=$A/E-0194/b; mkdir -p $O; [ "$E170_DM" = 1 ] || exit 2; S=$A/E-0191/specs/bHF_$1.json; L=$A/E-0191/logs/bHF_$1.log
export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))") TRITON_CACHE_DIR=/tmp/triton_194bh E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0183/plans/HX1017.pt
python -u $A/work/rloop/experiments/E-0194/code/res194b.py --spec $S --out $O/HF_$1.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "res194\]" $L | cut -c1-250; echo ok
