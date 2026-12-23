#!/bin/bash
# run191a18.sh NAME PLAN: step 18, forced full-length read (br190.py, specs/NAME.json, plan PLAN); outputs and logs on the project disk (calls/)
set -u; cd /SSD/actquant_rloop/E-0191; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; O=$C/E-0191/calls; [ "$E170_DM" = 1 ] || exit 2; mkdir -p $O/px_out; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_191x; L=$O/joblogs/$1.log
case $2 in HX1017) P=$A/E-0183/plans/HX1017.pt;; DB7) P=$A/E-0189/plans/DB7.pt;; W5S) P=$A/E-0190/plans/W5S.pt;; *) exit 3;; esac
export E168_PLAN=$P E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/$1.json'))['rows']))")
python -u $C/E-0190/code/br190.py --spec specs/$1.json --out $O/px_out/$1.jsonl > $L 2>&1 || { tail -n 20 $L | cut -c1-500; exit 1; }
echo "$1 $2 ok"
