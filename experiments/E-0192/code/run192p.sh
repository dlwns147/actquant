#!/bin/bash
# run192p.sh CONST PLAN: step 2c, free from the prefixes of specs/py_PLAN.json with constants CONST (E-0191/code/cmp191.py)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; O=$C/E-0191/calls; S=$C/E-0191/code; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2
case $2 in W5S) export E168_PLAN=$A/E-0190/plans/W5S.pt;; HX1017) export E168_PLAN=$A/E-0183/plans/HX1017.pt;; *) exit 3;; esac
export E190_LAM=32 PYTHONPATH=$S:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_191c E191_CMP=$1 E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/py_$2.json'))['rows']))"); L=$O/joblogs/py_$1.log
python -u $S/cmp191.py --spec specs/py_$2.json --out $O/px_out/py_$1.jsonl > $L 2>&1 || { tail -n 20 $L | cut -c1-500; exit 1; }; echo "$1 ok"
