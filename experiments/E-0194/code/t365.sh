#!/bin/bash
# t365.sh NAME (step 365; through gs14c.sh GPU t365.sh s365a), one L40S: the parity test of cut365.py. Spec NAME (made by mk365.py from q179r50X0 when not there) run twice, each under its own name, then cmp365.py
#  NAME_o  E346_OLD=1: the old state cuts, with hook346.py's clock and record of stored bytes      NAME_n  cut365.py      (both: no prompt files, the card waited for at every timed part, so the seconds belong to the part)
# Comes back: logs/NAME.log (all that is printed here), b/NAME.jsonl.t365.txt (the comparison). Runs of an earlier start are moved to b/old365_TIME. Last line: t365 PASS | FAIL
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; P=$A/E-0191/specs; j=$1
case $j in s365[a-z]) ;; *) echo "t365: $j is not a spec name of this test (s365a)"; echo "t365 FAIL"; exit 1;; esac
export PYTHONDONTWRITEBYTECODE=1
[ -f $P/$j.json ] || python3 $C/mk365.py q179r50X0 $j || { echo "t365 FAIL"; exit 1; }
t=$O/old365_$(date +%m%d_%H%M%S); for f in $O/$j.jsonl* $O/${j}_[on].jsonl* $O/${j}_[on]_pk.jsonl* $L/$j.log $L/${j}_[on].log $L/${j}_[on]_pk.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/; }; done
all() {
 local r=0 m
 for m in o n; do cp -n $P/$j.json $P/${j}_$m.json; cmp -s $P/$j.json $P/${j}_$m.json || { echo "${j}_$m.json is another spec"; echo "t365 FAIL"; return 1; }; done
 export E346_TIME=1 E346_CRC=1 E346_CACHE=off RF_SLOTS=16; unset J115_CHK E300_CHK E346_OLD K361_SLOW E346_EVERY E346_ITEMS
 for m in o n; do echo "== ${j}_$m $(date +%T)"; if [ $m = o ]; then E346_OLD=1 bash $C/k365.sh ${j}_$m; else bash $C/k365.sh ${j}_$m; fi || { echo "${j}_$m did not end well"; r=1; break; }; done
 echo "== compare $(date +%T)"; [ $r = 0 ] && python3 $C/cmp365.py $j | tee $O/$j.jsonl.t365.txt
 grep -q "^cmp365 same" $O/$j.jsonl.t365.txt 2>/dev/null && [ $r = 0 ] && echo "t365 PASS" || echo "t365 FAIL"; }
all 2>&1 | tee $L/$j.log; tail -n 1 $L/$j.log | grep -q "t365 PASS"
