#!/bin/bash
# run211l.sh s211l (gs14b.sh): write-correction constants of 2 bit with NEAREST rounding (no dither), by arm X's recipe (run210l.sh): pass 0 = s209f0 on file, then pass 1, pass 2 -> E-0191/out/coef/U2np1_cmp.npz, U2nu_cmp.npz
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; W=$A/E-0194/law; O=$A/E-0194/b/s211l.jsonl; cd $A/E-0191
export E170_DM=0 E184_QDEC=0 E190_LAM=32 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$C:$X/E-0190/code:$X/E-0191/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_209 E168_PLAN=$A/E-0194/U2n.pt E93_MF=48
[ -s $W/U2n.jsonl.gain.npz ] || cp $A/E-0194/b/s209f0.jsonl.gain.npz $W/U2n.jsonl.gain.npz || exit 3
[ -f $E168_PLAN ] || cp $A/E-0194/U2.pt $E168_PLAN      # the constants carry the plan's name
python3 -c "import json;J=json.load(open('$A/E-0194/b/sp209.json'));J['plan']='U2n';json.dump(J,open('/tmp/sp211.json','w'))" || exit 3
for z in "1 U2np1" "2 U2nu"; do set -- $z; python3 $C/law39.py const U2n $1 || exit 4
 [ -s $W/$2.jsonl.gain.npz ] || E191_CMP=$2 python -u $C/nod209f.py --spec /tmp/sp211.json --out $W/$2.jsonl > logs/law_$2.log 2>&1 || { tail -n 15 logs/law_$2.log | cut -c1-500; exit 1; }
 grep "nod209\|brn11\|cmp191\]" logs/law_$2.log | cut -c1-400; cp $W/$2.jsonl.gain.npz $O.$2.gain.npz; cp $A/E-0191/out/coef/$2_cmp.npz $O.$2_cmp.npz; echo "$2 ok"; done 2>&1 | tee logs/s211l.log
