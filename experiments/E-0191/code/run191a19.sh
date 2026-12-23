#!/bin/bash
# run191a19.sh CONST PLAN: step 19, the forced read of step 18 (specs/px_PLAN.json) with the compensated write (cmp191.py, constants CONST) -> calls/px_out/pc_CONST.jsonl
set -u; cd /SSD/actquant_rloop/E-0191; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; O=$C/E-0191/calls; [ "$E170_DM" = 1 ] || exit 2
export E190_LAM=32 PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_191c E191_CMP=$1; L=$O/joblogs/pc_$1.log
case $2 in HX1017) export E168_PLAN=$A/E-0183/plans/HX1017.pt;; W5S) export E168_PLAN=$A/E-0190/plans/W5S.pt;; *) exit 3;; esac
export E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/px_$2.json'))['rows']))")
python -u $C/E-0191/code/cmp191.py --spec specs/px_$2.json --out $O/px_out/pc_$1.jsonl > $L 2>&1 || { tail -n 20 $L | cut -c1-500; exit 1; }
grep "cmp191\]" $L | cut -c1-400; echo "$1 $2 ok"
