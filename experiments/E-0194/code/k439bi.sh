#!/bin/bash
# k371.sh SPEC.. (step 371; gs14d.sh GPU k371.sh SPEC..) = k365o.sh for driver joint371 (arm O plain: arm O with the rivals' state codec, d371.py): go371.py in place of go183.py, refill371.py / refill371o.py in place of refill199.py / refill365o.py, E190_LAM=0 in place of 32, E371_PLAIN=1. Grouped state cuts (cut365.py) and prompt files (pcache346.py) on
# Prompt files: pcache346.fixed() takes every env E<n>_* but E346 E300 E285 E194 E93_MF E168_PLAN E191_CMP E180_FUSE into the key, so E371_PLAIN=1 and E190_LAM=0 give this arm its own files: no file of another arm is read, none of this arm's is read by another
# A run FAILS, and no file gets the plain name, unless its log shows: lam 0.0 at the table, 'codes changed 0.0000' (br190: the 8-bit store, counted by the kernel), and d371's last line (every launch without dither and read-shaped rounding, lower stores' counters 0)
# K361_SLOW=1, E346_OLD=1, E346_EVERY, E346_ITEMS, E346_CRC, K365_DRY=1: as k365o.sh. Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; export PYTHONDONTWRITEBYTECODE=1
rep() { case $1 in *"$2"*) printf '%s\n' "${1//"$2"/"$3"}";; *) echo "k371: a script this one reads has changed ($2)" >&2; return 1;; esac; }
for j in "$@"; do
 if [ "${K365_DRY:-}" != 1 ]; then d=$(python3 -c "import json;print(json.load(open('/SSD/actquant_rloop/E-0191/specs/$j.json'))['driver'])") || { bad=1; continue; }
  [ "$d" = joint371 ] || { echo "k371: $j has driver $d, only joint371 here"; bad=1; continue; }; fi
 export G353=go371.py E346_BASE=refill371.py E180_FUSE=1 E371_PLAIN=1; B=refill371o.py; [ "${K361_SLOW:-}" = 1 ] && B=refill371.py
 s=$(KQ_DRY=1 bash $C/k199.sh) && s=$(rep "$s" '$C/go183.py refill179kq.py --base refill199.py' "\$C/kivi439b.py refill179kq.py --base $B") && s=$(rep "$s" 'export E190_LAM=32 ' 'export E190_LAM=0 ') && s=$(rep "$s" '= joint199 ]' '= joint371 ]') || { bad=1; continue; }
 [ "${K365_DRY:-}" = 1 ] && { printf '%s\n' "$s"; continue; }
 ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k371 $j || { echo "$j FAIL"; bad=1; continue; }
 p=$(python3 -c "import json;print('[1-9]' if max(len(r['prompt_ids']) for r in json.load(open('/SSD/actquant_rloop/E-0191/specs/$j.json'))['rows'])>128 else '')")      # prompts of one piece carry nothing on
 g=$L/${j}_pk.log; no() { echo "$j FAIL: $1"; bad=1; ok=0; }; ok=1
 grep -q "^\[br190\] table .*, lam 0\.0$" $g || no "the table line does not say lam 0.0"
 grep "^\[br190\] rsr:" $g | grep -q "codes changed 0\.0000," && ! grep "^\[br190\] rsr:" $g | grep -qv "codes changed 0\.0000," || no "read-shaped rounding changed codes, or its line is missing"
 grep "^\[d371\] end:" $g | grep -qE "launches [1-9][0-9]*, at 2 bit [1-9][0-9]*, with a dither 0, with read-shaped rounding 0, by other kernels 0;.* plain codec: True$" || no "d371: a launch with the dither or read-shaped rounding, or no last line"
 grep "^\[k355\] prompt" $g | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: $p[0-9]*, coded at a prompt's end: [1-9]" || no "the exact prompt rule was not at work"
 grep "^\[k183\] launched" $g | grep -q "'fused[_row]*': [1-9]" || no "the new kernels did not run"
 if [ "${K361_SLOW:-}" != 1 ]; then grep -q "^\[t346\]" $g || no "the fast path was not at work"
  [ "${E346_OLD:-}" = 1 ] || { grep -qE "^\[c365\] cuts: events [1-9].*cuts not taken 0" $g && grep -qE "^\[d371\] end:.* at cuts together [1-9]" $g; } || no "the grouped state cuts were not at work, or not with the plain encode"; fi
 [ $ok = 1 ] || continue
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $g $L/$j.log; done; exit $bad
