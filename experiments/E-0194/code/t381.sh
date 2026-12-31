#!/bin/bash
# t381.sh t381[a-z] (container; gs14d.sh GPU t381.sh t381): parity and speed of cut381.py on ONE card, one run after the other, about 15 minutes. All that is printed goes to logs/NAME.log too
#  1 test381.py gpu    random stores, real fit kernel: old = new, bytes; ms an event old and new, with and without the full check; waits inside an event
#  2 parity            q179p8Op (k371.sh / k371c.sh), q179p8O (k365o.sh / k365oc.sh), each without (_o) and with (_n) the layer; E346_CRC=1: sums over all stored bytes too. Outputs and ledgers held together with cmp
#  3 speed             q179t8Op, 100 rows in 100 slots, without and with: seconds, card busy %, ms a cut event; outputs held together too (events with several rows)
#  Last lines: 'PARITY PASS' | 'PARITY FAIL' (2 and 3), 'STATE CUTS ..', 'SPEED x ..'; then 'NAME PASS' | 'NAME FAIL'. No prompt files in any run (E346_CACHE=off). Runs are named SPEC381[a-z]_o / _n
#  A second try takes a new letter: t381.sh t381b. Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; L=$A/E-0191/logs; O=$A/E-0194/b; P=$A/E-0191/specs; n=$1; export PYTHONDONTWRITEBYTECODE=1
[[ $n =~ ^t381[a-z]?$ ]] || { echo "t381.sh: the name must be t381 or t381a .. t381z"; exit 2; }; s=${n#t}
ls $L/$n.log $P/q179*8O*${s}_[on].json $O/q179*8O*${s}_[on]* $L/q179*8O*${s}_[on]* 2>/dev/null | grep -q . && { echo "files of $n are there: take another letter"; exit 2; }
unset K361_SLOW E346_OLD E346_EVERY E346_ITEMS E346_TIME K368_CHK J115_CHK K365_DRY K358_DRY E346_CRC K381_EVERY K381_FIRST K381_LOOKL; export E346_CACHE=off; t0=$SECONDS
pair() { # SPEC SLOTS CRC OLD NEW
 local j=$1 m b x; export RF_SLOTS=$2; [ $3 = 1 ] && export E346_CRC=1 || unset E346_CRC
 for m in o n; do b=$j${s}_$m; cp -n $P/$j.json $P/$b.json; cmp $P/$j.json $P/$b.json || return 1; [ $m = o ] && x=$4 || x=$5
  echo "== $b $x, at $((SECONDS-t0)) s"; python3 $C/test378.py time $C/$x $b 2>&1 | grep -v "^GPU \|^cp: \|^\[j107\] check"; done
 python3 $C/test381.py same $j${s}_o $j${s}_n; }
all() {
 local ok=1
 ( export PYTHONPATH=$C/cut381 TRITON_CACHE_DIR=/tmp/triton_all; python3 -u $C/test381.py gpu 2>&1 | grep -v "Warning" )
 pair q179p8Op 3 1 k371.sh k371c.sh || ok=0; pair q179p8O 3 1 k365o.sh k365oc.sh || ok=0
 pair q179t8Op 100 0 k371.sh k371c.sh || ok=0
 echo "== all runs done after $((SECONDS-t0)) s"; [ $ok = 1 ] && echo "PARITY PASS" || echo "PARITY FAIL"
 python3 $C/test381.py cuts q179t8Op${s}_o q179t8Op${s}_n || echo "STATE CUTS not measured"
 python3 $C/test378.py speed q179t8Op${s}_o q179t8Op${s}_n || echo "SPEED not measured"; }
all 2>&1 | tee $L/$n.log | cut -c1-1500
# k365o.sh ends with rc 1 for prompts under 128 tokens ('the exact prompt rule was not at work', as in t378.sh): not a fault here; any other FAIL line is one
grep "FAIL" $L/$n.log | grep -v "^PARITY FAIL\|q179p8O${s}_[on] FAIL: the exact prompt rule was not at work" > /dev/null && b=1 || b=0
grep -q "^test381 gpu PASS" $L/$n.log && grep -q "^PARITY PASS" $L/$n.log && grep -q "^STATE CUTS " $L/$n.log && grep -q "^SPEED x" $L/$n.log && [ $b = 0 ] && echo "$n PASS" | tee -a $L/$n.log || { echo "$n FAIL" | tee -a $L/$n.log; exit 1; }
