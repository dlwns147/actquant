#!/bin/bash
# run194p4.sh KEY (ET_z0, PT_m, EB_z1, smoke): step 32, exact state, benchmark items; ET, PT, smoke: loss of old content only while thinking (lin194g.py); EB: throughout (lin194r.py) -> E-0194/b/p32_KEY.jsonl
set -u; export E191_RSR=0; A=/SSD/actquant_rloop; cd $A/E-0190; C=$A/work/rloop/experiments; O=$A/E-0194/b; [ "$E170_DM" = 1 ] || exit 2; S=$A/E-0191/specs/p32_$1.json; L=$A/E-0191/logs/p32_$1.log
export E190_LAM=32 E190_EPS=0.2 TRITON_CACHE_DIR=/tmp/triton_194p4 PYTHONPATH=$C/E-0194/code:$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-} E191_LIN=$(case $1 in P*) echo S77;; *) echo E77;; esac) E168_PLAN=$A/E-0183/plans/HX1017.pt E93_MF=$(python3 -c "import json;print(len(json.load(open('$S'))['rows']))")
P=lin194g.py; case $1 in EB*) P=lin194r.py;; esac
python -u $C/E-0194/code/$P --spec $S --out $O/p32_$1.jsonl > $L 2>&1 || { tail -n 20 $L | cut -c1-600; exit 1; }; grep "lin194[gr]\]\|done {" $L | cut -c1-300; echo "$1 ok"
