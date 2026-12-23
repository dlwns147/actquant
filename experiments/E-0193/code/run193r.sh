#!/bin/bash
# run193r.sh TAG SPEC ROLE UNTIL_ALL : all 8 layers switch at UNTIL_ALL
set -u; cd /SSD/actquant_rloop/E-0193; [ "$E170_DM" = 1 ] || exit 2; T=$1; SP=$2; export E193_ROLE=$3 E193_UNTIL="[$4,$4,$4,$4,$4,$4,$4,$4]"
export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_193 E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$SP.json'))['rows']))")
python -u /SSD/actquant_rloop/work/rloop/experiments/E-0193/code/brk193r.py --spec specs/$SP.json --out out/$T.jsonl > logs/$T.log 2>&1 || { tail -n 20 logs/$T.log | cut -c1-600; exit 1; }
grep -a "brk193\|done {" logs/$T.log | cut -c1-400; echo "$T ok"
