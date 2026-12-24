#!/bin/bash
# run194l.sh C9|D9: law of one write (a, b, c) of the plan as deployed (constants ZERO) and with its compensation (C9u / D9u), on the texts of step 10b; = run191c17.sh law, other plan file -> E-0194/law/NAME.jsonl.gain.npz
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; P=$C/E-0191/code; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; mkdir -p $A/E-0194/law
export E190_LAM=32 PYTHONPATH=$C/E-0190/code:$P:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194l E168_PLAN=$A/E-0194/$1.pt; S=/tmp/sp_$1.json
export E93_MF=$(python3 -c "import json;J=json.load(open('specs/sp_HX1017.json'));J['plan']='$1';json.dump(J,open('$S','w'));print(len(J['rows']))")
for c in ZERO ${1}u; do n=$1; [ $c = ZERO ] || n=$c; L=logs/law_$n.log; E191_CMP=$c python -u $P/brn12_191.py --spec $S --out $A/E-0194/law/$n.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "brn11\|cmp191\]\|br185\] done" $L | tail -3 | cut -c1-300; echo "$n ok"; done
