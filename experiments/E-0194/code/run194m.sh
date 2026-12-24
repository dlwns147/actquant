#!/bin/bash
# run194m.sh NAME WIDTH|bits.npy: step 39b, law of one write of a width map as deployed (ZERO), with pass 1 and with pass 2 of the compensation (constants fitted in the job) -> E-0194/law/NAME, NAMEp1, NAMEu .jsonl.gain.npz
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; P=$C/E-0191/code; H=$C/E-0194/code; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; mkdir -p $A/E-0194/law; N=$1
[ -f $A/E-0194/$N.pt ] || python3 $H/law39.py plan $N $2 || exit 3
export E190_LAM=32 PYTHONPATH=$C/E-0190/code:$P:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194m E168_PLAN=$A/E-0194/$N.pt; S=/tmp/sp_$N.json
export E93_MF=$(python3 -c "import json;J=json.load(open('specs/sp_HX1017.json'));J['plan']='$N';json.dump(J,open('$S','w'));print(len(J['rows']))")
for z in "ZERO $N" "${N}p1 ${N}p1" "${N}u ${N}u"; do set -- $z; [ $1 = ${N}p1 ] && { python3 $H/law39.py const $N 1 || exit 4; }; [ $1 = ${N}u ] && { python3 $H/law39.py const $N 2 || exit 4; }
 L=logs/law_$2.log; E191_CMP=$1 python -u $P/brn12_191.py --spec $S --out $A/E-0194/law/$2.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "brn11\|cmp191\]\|br185\] done" $L | tail -3 | cut -c1-300; echo "$2 ok"; done
