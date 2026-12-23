#!/bin/bash
# run193a.sh SPEC [T0]
set -u; cd /SSD/actquant_rloop/E-0193; [ "$E170_DM" = 1 ] || exit 2; SP=$1; export E193_T0=${2:-12544} E193_UNTIL='[18432,18432,18432,18432,18432,18432,18432,18432]'
export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_193 E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$SP.json'))['rows']))")
python -u /SSD/actquant_rloop/work/rloop/experiments/E-0193/code/att193b.py --spec specs/$SP.json --out out/${SP}b.jsonl > logs/${SP}b.log 2>&1 || { tail -n 20 logs/${SP}b.log | cut -c1-600; exit 1; }
grep -a "att193" logs/${SP}b.log | cut -c1-400
