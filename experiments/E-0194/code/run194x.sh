#!/bin/bash
# run194x.sh smoke | DB7 | HX: step 16 (res194.py) -> E-0191/out/f/kR_*.jsonl. smoke = realised loss check without the graph, then the same rows with it
set -u; A=/SSD/actquant_rloop; cd $A/E-0191; C=$A/work/rloop/experiments/E-0194/code; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_194x E168_PLAN=$A/E-0189/plans/DB7.pt
r() { export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/kR_$1.json'))['rows']))"); python -u $C/res194.py --spec specs/kR_$1.json --out out/f/kR_$1$2.jsonl ${3:-} > logs/f_kR_$1$2.log 2>&1 || { tail -n 15 logs/f_kR_$1$2.log | cut -c1-500; exit 1; }; grep "res194\]\|done {" logs/f_kR_$1$2.log | cut -c1-260; }
case $1 in smoke) E194_CHK=1 r s _chk --no-graph; r s _g;; DB7) r DB7 "";; HX) export E168_PLAN=$A/E-0183/plans/HX1017.pt; r HX "";; esac; echo ok
