#!/bin/bash
# run194p2.sh KEY (PA_m, PG_z0, ... , smoke; EA_, EG_: step 30, heads of E77): step 29, exact state, benchmark items, forgetting of the 77 slowest heads by SOURCE (lin194p.py) -> E-0194/b/p29_KEY.jsonl
set -u; export E191_RSR=0; A=/SSD/actquant_rloop; cd $A/E-0190; C=$A/work/rloop/experiments; O=$A/E-0194/b; [ "$E170_DM" = 1 ] || exit 2; S=$A/E-0191/specs/p29_$1.json; L=$A/E-0191/logs/p29_$1.log
export E190_LAM=32 E190_EPS=0.2 TRITON_CACHE_DIR=/tmp/triton_194p2 PYTHONPATH=$C/E-0194/code:$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-} E191_LIN=$(case $1 in E*) echo E77;; *) echo S77;; esac) E168_PLAN=$A/E-0183/plans/HX1017.pt E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
python -u $C/E-0194/code/lin194p.py --spec $S --out $O/p29_$1.jsonl > $L 2>&1 || { tail -n 20 $L | cut -c1-600; exit 1; }; grep "lin194p\]\|lin191\]\|done {" $L | cut -c1-250; echo "$1 ok"
