#!/bin/bash
# t413.sh NAME (step 413; gs14d.sh GPU t413.sh t413a): every on-card test of state413.py, one card, one leg after another. NAME = t413[a-z]; a second try takes a new letter. Never replaces a file
#  specs  s413ogX (from q179r50Og0), s413hX (from q179r50H0): 8 rows in 6 slots: first 2 rows whose recorded answers were shortest (their slots are filled again: pages of other texts move), then 6 with answers of >= 3,200 tokens (state cuts from 1,536 tokens, 2-bit KV from about 2,900)
#  legs   Og: _413o (present engine, grouped cuts, pieces of 1,024) | _413 (pool, grouped, pieces of 64) | _413s (pool, one by one)      H: _413o | _413
#         all checks on (J115_CHK, ref179 on 3 rows, end check with deepcopy), state codes and KV pages summed every 64 tokens and at every cut (crc276), no prompt files
#  held   cmp276.py: tokens, every field of the text file, every array of every .npz (ledger, cuts, errors, KV records, crc of the stored codes). Torch peak and ledger of every leg are printed by k413.sh: told, no gate
# RESULT EXPECTED, last lines:  Og pool PASS / Og single PASS / H pool PASS / t413X PASS
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; P=$A/E-0191/specs; n=$1; export PYTHONDONTWRITEBYTECODE=1
[[ $n =~ ^t413[a-z]$ ]] || { echo "t413: the name must be t413a .. t413z"; exit 2; }; z=${n#t413}; g=s413og$z; h=s413h$z
ls $L/$n.log $P/$g.json $P/$h.json $O/$g* $O/$h* $L/$g* $L/$h* 2>/dev/null | grep -q . && { echo "files of $n are there: take another letter"; exit 2; }
all() {
 local r=0 ran=
 for x in "q179r50Og0 $g" "q179r50H0 $h"; do python3 - $P $O $x <<'P' || return 1
import json,sys,os
P,O,src,name=sys.argv[1:];D=json.load(open(f'{P}/{src}.json'));f=f'{O}/{src}.jsonl';assert os.path.exists(f),(f,'the recorded run is not here')
n={x['rid']:len(x['gen']) for x in map(json.loads,open(f))};R=D['rows'];by=sorted(range(len(R)),key=lambda i:(n[R[i]['rid']],i));long=[i for i in by if n[R[i]['rid']]>=3200][:6];assert len(long)==6,'not enough long answers'
D['rows']=[R[i] for i in by[:2]+long];D['mf']=6
with open(f'{P}/{name}.json','x') as o: json.dump(D,o)
print(f'[t413] {name}: rows {by[:2]+long} of {src}, recorded lengths {[n[R[i]["rid"]] for i in by[:2]+long]}')
P
 done
 export K413_TEST=1 RF_SLOTS=6 J115_CHK=1 FULL179_CHECK=1 W179_ROWS=3 W179_LAYERS=0,7 S276_TAP=64 E346_CACHE=off TRITON_CACHE_DIR=/tmp/triton_all
 unset E346_ITEMS E346_EVERY E346_OLD E346_CRC K361_SLOW
 for j in ${g}_413o ${g}_413 ${g}_413s ${h}_413o ${h}_413; do echo "== $j, at $SECONDS s"; bash $C/k413.sh $j && ran="$ran $j " || r=1; done
 held() { echo "== $1"; if [[ $ran == *" $2 "* && $ran == *" $3 "* ]] && python3 $C/cmp276.py $O/$2.jsonl $O/$3.jsonl; then echo "$1 PASS"; else echo "$1 FAIL"; r=1; fi; }
 held "Og pool" ${g}_413o ${g}_413; held "Og single" ${g}_413o ${g}_413s; held "H pool" ${h}_413o ${h}_413
 return $r; }
all 2>&1 | tee $L/$n.log | cut -c1-1500
if [ ${PIPESTATUS[0]} = 0 ]; then echo "$n PASS" | tee -a $L/$n.log; else echo "$n FAIL" | tee -a $L/$n.log; exit 1; fi
