#!/bin/bash
# t371.sh t371[suffix] (container; gs14d.sh GPU t371.sh t371): parity test of arm O plain (step 371), about 8 minutes on one card, last line of logs/NAME.log 'NAME PASS' or 'NAME FAIL'
#  1 test371.py unit   stored bytes = the rivals' own step (arm N; plans of A, H), every cut = nearest coding of the old matrix by a torch reference; no model
#  2 q179xs1Op         3 rows, cuts the old way one by one (E346_OLD=1: no prompt files, state159b.convert), k371.sh
#  3 q179xf1Op         the same rows, grouped cuts, every cut event also by the old encode (E346_EVERY=1), k371.sh
#  4 test371.py cmp    tokens, log-probs and the record of stored bytes (E346_CRC=1) of 2 and 3 the same; both logs without dither and read-shaped rounding
#  A second try needs new names: t371.sh t371b runs 1 again and takes 2 and 3 from file when they are there and whole; files are never replaced
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; L=$A/E-0191/logs; O=$A/E-0194/b; export PYTHONDONTWRITEBYTECODE=1; mkdir -p $L /tmp/triton_all
n=$1; [[ $n == t371* ]] || { echo "t371.sh: the name must begin with t371"; exit 2; }; [ -e $L/$n.log ] && { echo "$L/$n.log is there: take another name (t371b)"; exit 2; }; bad=0; t0=$SECONDS
{ ( export E371_PLAIN=1 E190_LAM=0 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test371.py unit 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" ); echo "[t371] unit done after $((SECONDS-t0)) s"
  export RF_SLOTS=3 E346_CRC=1
  for j in q179xs1Op q179xf1Op; do [ -s $O/$j.jsonl ] && { echo "[t371] $j is on file: used"; continue; }; if [ $j = q179xs1Op ]; then E346_OLD=1 bash $C/k371.sh $j; else E346_EVERY=1 bash $C/k371.sh $j; fi; echo "[t371] $j rc $? after $((SECONDS-t0)) s"; done
  python3 $C/test371.py cmp q179xs1Op q179xf1Op; } 2>&1 | tee $L/$n.log | cut -c1-1500
for w in "^test371 unit PASS" "^test371 cmp PASS"; do grep -q "$w" $L/$n.log || bad=1; done; grep -q "^q179x[sf]1Op FAIL" $L/$n.log && bad=1
[ $bad = 0 ] && echo "$n PASS" | tee -a $L/$n.log || echo "$n FAIL" | tee -a $L/$n.log; exit $bad
