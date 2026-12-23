#!/bin/bash
# run192q.sh PLAN K: step 6, smoke (8 rows, 48 tokens) then the free run of specs/gPLAN_K.json with constants PLAN (E-0191/code/cmp191.py)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; O=$C/E-0191/calls; S=$C/E-0191/code; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2
export E168_PLAN=$A/E-0191/$1.pt E190_LAM=32 PYTHONPATH=$S:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_191c E191_CMP=$1
r() { L=$O/joblogs/g_$1_$2.log; E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/g$1_$2.json'))['rows']))") python -u $S/cmp191.py --spec specs/g$1_$2.json --out $3 > $L 2>&1 || { tail -n 20 $L | cut -c1-500; exit 1; }; grep "cmp191\]" $L | cut -c1-300; }
r $1 s /tmp/smoke_$1_$2.jsonl; echo smoke ok; r $1 $2 $O/c_out/$1_$2.jsonl; echo "$1 $2 ok"
