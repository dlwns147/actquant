#!/bin/bash
# k346t.sh SPEC (step 346; through gs14c.sh GPU k346t.sh s346a), one L40S, under 25 minutes: the spec (mk346.py) three times, each under its own name, then test346.py
#  SPEC_o   the old program: refill300.py's, with a clock and a record of stored bytes beside it (E346_OLD=1)
#  SPEC_c   new, prompts read the slow way and kept as files in a folder of this test
#  SPEC_w   new, prompts from those files (the first one also read the slow way and compared)
# Comes back: logs/SPEC.log (all that is printed here), b/SPEC.jsonl.t346.txt (the comparison). Runs of an earlier start are moved to b/old346_TIME. Last line: k346 PASS | FAIL
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; P=$A/E-0191/specs; j=$1
case $j in s346[a-z]) ;; *) echo "k346t: $j is not a spec of mk346.py"; echo "k346 FAIL"; exit 1;; esac
[ -f $P/$j.json ] || { echo "no spec $P/$j.json"; echo "k346 FAIL"; exit 1; }
t=$O/old346_$(date +%m%d_%H%M%S); for f in $O/$j.jsonl* $O/${j}_[ocw].jsonl* $O/${j}_[ocw]_pk.jsonl* $L/$j.log $L/${j}_[ocw].log $L/${j}_[ocw]_pk.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/; }; done
all() {
 local r=0 m
 for m in o c w; do cp -n $P/$j.json $P/${j}_$m.json; cmp -s $P/$j.json $P/${j}_$m.json || { echo "${j}_$m.json is another spec"; echo "k346 FAIL"; return 1; }; done
 export E346_TIME=1 E346_CRC=1 RF_SLOTS=16 PYTHONDONTWRITEBYTECODE=1; unset J115_CHK E300_CHK
 export E346_CACHE=/dev/shm/aqrl_tmp/prompt_cache_test346_$(date +%m%d_%H%M%S)      # empty: _c is really cold; about 5.1 GB
 for m in o c w; do
  export E346_OLD=0 E346_VERIFY=1; [ $m = o ] && E346_OLD=1; echo "== ${j}_$m $(date +%T)"; bash $C/k346.sh ${j}_$m || { echo "${j}_$m did not end well"; r=1; break; }; done
 echo "== compare $(date +%T)"; [ $r = 0 ] && python3 $C/test346.py $j | tee $O/$j.jsonl.t346.txt
 rm -f "$E346_CACHE"/pc346_*.bin && rmdir "$E346_CACHE" 2>/dev/null      # this test's own files only
 grep -q "^test346 same" $O/$j.jsonl.t346.txt 2>/dev/null && [ $r = 0 ] && echo "k346 PASS" || echo "k346 FAIL"; }
all 2>&1 | tee $L/$j.log; tail -n 1 $L/$j.log | grep -q "k346 PASS"
