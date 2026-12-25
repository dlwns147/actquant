#!/bin/bash
# run194b98.sh SPEC...: step 98, HX1017 real codec + DB7's loss of old content in the 56 heads (res98.py; = run194bd.sh); bHK_KK, e35_HK, d98_i -> E-0194/b/NAME.jsonl
set -u; A=/SSD/actquant_rloop; cd $A/E-0191 || exit 2; O=$A/E-0194/b; mkdir -p $O; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 E190_EPS=0.2 TRITON_CACHE_DIR=/tmp/triton_194b98 E168_PLAN=$A/E-0183/plans/HX1017.pt; rc=0
for j in "$@"; do S=$A/E-0191/specs/$j.json; L=$A/E-0191/logs/$j.log; export E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $A/work/rloop/experiments/E-0194/code/res98.py --spec $S --out $O/${j#b}.jsonl > $L 2>&1 && { grep "res194\]" $L | cut -c1-250; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
