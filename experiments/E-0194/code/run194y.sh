#!/bin/bash
# run194y.sh WT:STATE:PEN:PART...: step 17. WT = w4 | w16, STATE = EX (exact) | HX | DB (7 MB, rsr), PEN = 0 | 1.5, PART = 0a 0b 1a 1b; the 200 development prompts, same seeds -> E-0191/out/f/y_*.jsonl. Env MFN = smoke rows
set -u; A=/SSD/actquant_rloop; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_194y; HX=$A/E-0183/plans/HX1017.pt
for y in "$@"; do IFS=: read -r w s p k <<< "$y"; N=y_${w}_${s}_${p}_$k; E168_PLAN=$HX
  case $s in EX) S=specs/fL22_$k.json;; HX) S=specs/fC9_$k.json;; DB) S=specs/fC9_$k.json; E168_PLAN=$A/E-0189/plans/DB7.pt;; esac; export E168_PLAN
  python3 -c "import json;J=json.load(open('$S'));J['plan']='$(basename $E168_PLAN .pt)';M=int('${MFN:-0}');J['rows']=J['rows'][:M] if M else J['rows'];[r.update(n_end=200) for r in J['rows'] if M];json.dump(J,open('/tmp/$N.json','w'))"; [ -n "${MFN:-}" ] && N=smoke_$N
  export E93_MF=${MFN:-100} PEN=$p; [ $w = w16 ] && export FPW=1 || export FPW=0
  python -u $A/work/rloop/experiments/E-0194/code/pen194.py --spec /tmp/${N#smoke_}.json --out out/f/$N.jsonl > logs/f_$N.log 2>&1 || { tail -n 15 logs/f_$N.log | cut -c1-500; exit 1; }; grep "pen194\]\|done {" logs/f_$N.log | cut -c1-250; echo "$N ok"; done
