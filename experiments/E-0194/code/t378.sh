#!/bin/bash
# t378.sh t378[a-z] (container; gs14d.sh GPU t378.sh t378): parity and speed of nb378.py on ONE card, one run after the other, about 22 minutes. All that is printed goes to logs/NAME.log too
#  1 test378.py gpu    copies behind a long queue, source changed at once; store and encode, bytes (about 20 s)
#  2 parity            q179p8Op (k371.sh), q179p8O (k365o.sh), q179p8F (k368.sh), each without (_o) and with (_n) the layer; E346_CRC=1 for the first two: sums over all stored bytes too. Outputs, ledgers held together with cmp
#  3 speed             q179t8Op, 100 rows in 100 slots, to 2,304 new tokens, without and with: seconds, card busy %, phases; outputs held together too (events with several rows)
#  Last lines: 'PARITY PASS' | 'PARITY FAIL' (2 and 3) and 'SPEED x ..'; then 'NAME PASS' | 'NAME FAIL'. No prompt files in any run (E346_CACHE=off), so both runs of a pair read their prompts alike
#  A second try takes a new letter: t378.sh t378b; its runs get names of their own. Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; L=$A/E-0191/logs; O=$A/E-0194/b; P=$A/E-0191/specs; n=$1; export PYTHONDONTWRITEBYTECODE=1
[[ $n =~ ^t378[a-z]?$ ]] || { echo "t378.sh: the name must be t378 or t378a .. t378z"; exit 2; }; [ -e $L/$n.log ] && { echo "$L/$n.log is there: take another letter"; exit 2; }; s=${n#t378}
unset K361_SLOW E346_OLD E346_EVERY E346_ITEMS E346_TIME K368_CHK J115_CHK K365_DRY K358_DRY E346_CRC; export E346_CACHE=off; t0=$SECONDS
pair() { # SPEC SLOTS CRC OLD NEW
 local j=$1 m b r=0; export RF_SLOTS=$2; [ $3 = 1 ] && export E346_CRC=1 || unset E346_CRC
 for m in o n; do b=$j$s; cp -n $P/$j.json $P/${b}_$m.json 2>/dev/null; cmp $P/$j.json $P/${b}_$m.json || return 1; [ $m = o ] && x=$4 || x=$5
  echo "== ${b}_$m $x, at $((SECONDS-t0)) s"; python3 $C/test378.py time $C/$x ${b}_$m 2>&1 | grep -v "^GPU \|^cp: \|^\[j107\] check"; done
 python3 $C/test378.py same ${j}${s}_o ${j}${s}_n; }
all() {
 local ok=1
 ( export PYTHONPATH=$C/nb378:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-}:$C E371_PLAIN=1 E190_LAM=0 E190_EPS=0.2 E194_COPY=0 E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test378.py gpu 2>&1 | grep -v "^\[d170\]\|^\[ls126\]\|Warning" )
 pair q179p8Op 3 1 k371.sh k371n.sh || ok=0; pair q179p8O 3 1 k365o.sh k365on.sh || ok=0; pair q179p8F 8 0 k368.sh k368n.sh || ok=0
 pair q179t8Op 100 0 k371.sh k371n.sh || ok=0
 echo "== all runs done after $((SECONDS-t0)) s"; [ $ok = 1 ] && echo "PARITY PASS" || echo "PARITY FAIL"
 python3 $C/test378.py speed q179t8Op${s}_o q179t8Op${s}_n || echo "SPEED not measured"; }
all 2>&1 | tee $L/$n.log | cut -c1-1500
# k365o.sh ends with rc 1 for prompts under 128 tokens ('the exact prompt rule was not at work', log 12-31 22:17): not a fault here; any other FAIL line is one
grep "FAIL" $L/$n.log | grep -v "^PARITY FAIL\|q179p8O${s}_[on] FAIL: the exact prompt rule was not at work" > /dev/null && b=1 || b=0
grep -q "^test378 gpu PASS" $L/$n.log && grep -q "^PARITY PASS" $L/$n.log && grep -q "^SPEED x" $L/$n.log && [ $b = 0 ] && echo "$n PASS" | tee -a $L/$n.log || { echo "$n FAIL" | tee -a $L/$n.log; exit 1; }
