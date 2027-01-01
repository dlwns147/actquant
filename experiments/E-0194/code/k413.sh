#!/bin/bash
# k413.sh JOB.. (step 413; gs14d.sh GPU k413.sh JOB..): accuracy spec SPEC of driver joint371 (arm Og) or joint214 (arm H) with state and KV in one pool (state413.py), 100 slots (RF_SLOTS overrides)
#  SPEC_413    pool, grouped state cuts (joint371) in pieces of E346_ITEMS=64 heads      SPEC_413d   the same + account of memory by owner (mem276d.py, OUT.mem276.txt)
#  SPEC_413s   pool, state cuts one by one (E346_OLD=1; the fallback; joint371 only)     SPEC_413o   present engine, deployed settings (E276=0; for the parity test)
# The run text is k371.sh's | k214.sh's own (read, not edited), with refill413.py in it, ledger368.py for arm H (= ledger214.py for its specs), and the names of the job: b/JOB.jsonl*, logs/JOB.log. Never replaces a file
# A job FAILS unless its log shows the engine asked for at work (k371.sh's checks for joint371, k361.sh's for joint214). Last lines: torch peak, largest sum of ledger bytes
# K413_DRY=1: prints env and text (no spec needed: K413_DRIVER=joint371 | joint214). K413_TEST=1: the caller's check knobs (J115_CHK, S276_TAP ..) are kept
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; bad=0; export PYTHONDONTWRITEBYTECODE=1
rep() { case $1 in *"$2"*) printf '%s\n' "${1//"$2"/"$3"}";; *) echo "k413: a script this one reads has changed ($2)" >&2; return 1;; esac; }
[ "${K413_TEST:-}" = 1 ] || unset J115_CHK FULL179_CHECK W179_ROWS W179_LAYERS S276_TAP E346_CRC E346_EVERY K361_SLOW K365_DRY K358_DRY K214_DRY KQ_DRY K368_CHK
items=${E346_ITEMS:-64}; slots=${RF_SLOTS:-100}
for j in "$@"; do
 unset E346_OLD E346_ITEMS E276 MEM276 G353 E346_BASE E180_FUSE E371_PLAIN
 case $j in *_413) m=pool;; *_413d) m=pool; export MEM276=1;; *_413s) m=pool; export E346_OLD=1;; *_413o) m=old;; *) echo "k413: $j is not SPEC_413 | _413d | _413s | _413o"; bad=1; continue;; esac
 q=${j%_413*}; if [ $m = old ]; then export E276=0; else export E276=1 E346_ITEMS=$items; fi
 if [ "${K413_DRY:-}" = 1 ]; then d=$K413_DRIVER; else d=$(python3 -c "import json;print(json.load(open('$A/E-0191/specs/$q.json'))['driver'])") || { bad=1; continue; }; fi
 case $d in
 joint371) export G353=go371.py E346_BASE=refill371.py E180_FUSE=1 E371_PLAIN=1; s=$(K365_DRY=1 bash $C/k371.sh $q) && s=$(rep "$s" '$C/kivi358.py refill179kq.py --base refill371o.py' '$C/kivi358.py refill413.py --base refill371o.py');;
 joint214) [ "${E346_OLD:-}" = 1 ] && { echo "k413: $j: arm H has no state cut"; bad=1; continue; }; export E346_BASE=refill214.py; s=$(K214_DRY=1 bash $C/k214.sh) && s=$(rep "$s" '$C/refill179kq.py --base refill214.py' '$C/kivi358.py refill413.py --base refill346.py') && s=$(rep "$s" '$C/ledger214.py check' '$C/ledger368.py check');;
 *) echo "k413: driver $d is not one of joint371, joint214"; false;; esac && s=$(rep "$s" 'run $j ${j}_pk ${RF_SLOTS:-} && chk $j ${j}_pk' 'run $j $j$SUF ${RF_SLOTS:-} && chk $j $j$SUF') || { bad=1; continue; }
 export SUF=${j#$q}
 if [ "${K413_DRY:-}" = 1 ]; then echo "## $j $d RF_SLOTS=$slots"; env | grep -E '^(E276|E346_[A-Z]+|E180_FUSE|E371_PLAIN|G353|MEM276|SUF)=' | sort; printf '%s\n' "$s"; continue; fi
 ls $O/$j.jsonl* $L/$j.log >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=$slots bash -c "$s" k413 $q || { echo "$j FAIL"; bad=1; continue; }
 g=$L/$j.log; ok=1; no() { echo "$j FAIL: $1"; bad=1; ok=0; }
 has() { grep -q "$1" $g || no "$2"; }
 has "^\[state413\] ledger:" "state413 did not run"
 if [ $m = old ]; then has "^\[state276\] E276=0" "not the present engine"
 else
  has "^\[state276\] 276d:" "state276d did not run"
  if [ $d = joint371 ]; then has "^\[state276\] state and KV in one pool" "the pool was not at work"; else has "^\[state276\] fixed state" "the new memory layout did not run"; fi
 fi
 p=$(python3 -c "import json;print('[1-9]' if max(len(r['prompt_ids']) for r in json.load(open('$A/E-0191/specs/$q.json'))['rows'])>128 else '')")
 grep "^\[k355\] prompt" $g | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: $p[0-9]*, coded at a prompt's end: [1-9]" || no "the exact prompt rule was not at work"
 has "^\[t346\]" "the fast path was not at work"
 if [ $d = joint371 ]; then
  has "^\[br190\] table .*, lam 0\.0$" "the table line does not say lam 0.0"
  grep "^\[br190\] rsr:" $g | grep -q "codes changed 0\.0000," && ! grep "^\[br190\] rsr:" $g | grep -qv "codes changed 0\.0000," || no "read-shaped rounding changed codes, or its line is missing"
  grep "^\[d371\] end:" $g | grep -qE "launches [1-9][0-9]*, at 2 bit [1-9][0-9]*, with a dither 0, with read-shaped rounding 0, by other kernels 0;.* plain codec: True$" || no "d371: a launch with the dither or read-shaped rounding, or no last line"
  grep "^\[k183\] launched" $g | grep -q "'fused[_row]*': [1-9]" || no "the new kernels did not run"
  if [ "${E346_OLD:-}" = 1 ]; then has "^\[state413\].*state cuts one by one: [1-9]" "no cut one by one"
  else
   grep -qE "^\[c365\] cuts: events [1-9].*cuts not taken 0" $g && grep -qE "^\[d371\] end:.* at cuts together [1-9]" $g || no "the grouped state cuts were not at work, or not with the plain encode"
   [ $m = old ] || has "^\[state413\].*state cuts grouped: [1-9]" "the grouped cuts did not run in the pool"
  fi
 fi
 [ "${MEM276:-}" != 1 ] || { [ -s $O/$j.jsonl.mem276.txt ] && ! grep -q "PROBE FAILED" $g || no "no account by owner"; }
 grep "^\[state276\]\|^\[mem276\]\|^\[state413\]" $g | cut -c1-900; grep "^\[pkv179k\] memory" $g | cut -c1-600
 [ $ok = 1 ] || continue
 [ $m = old ] || [ ! -s $O/$q.jsonl ] || python3 $C/cmp276.py $O/$q.jsonl $O/$j.jsonl tokens || echo "(told, no gate: tokens against the recorded run of $q; another card type draws others)"
 echo "$j complete"; done; exit $bad
