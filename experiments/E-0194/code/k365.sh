#!/bin/bash
# k365.sh SPEC.. (step 365; through gs14c.sh GPU k365.sh SPEC..) = k361.sh for driver joint187 (arm X) with refill365.py: state cuts of a step done together (cut365.py). Same outputs, names, refusals and checks, and a run fails if the grouped path was not at work
# K361_SLOW=1: k361.sh's own slow form (refill187.py, no fast path at all). E346_OLD=1: old program with hook346's clock and record. E346_EVERY, E346_ITEMS: see cut365.py. K365_DRY=1 prints the text that would run. Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; export PYTHONDONTWRITEBYTECODE=1
rep() { case $1 in *"$2"*) printf '%s\n' "${1//"$2"/"$3"}";; *) echo "k365: a script this one reads has changed ($2)" >&2; return 1;; esac; }
for j in "$@"; do
 d=$(python3 -c "import json;print(json.load(open('/SSD/actquant_rloop/E-0191/specs/$j.json'))['driver'])") || { bad=1; continue; }
 [ $d = joint187 ] || { echo "k365: $j has driver $d, only joint187 here (k361.sh)"; bad=1; continue; }
 export G353=go183.py E346_BASE=refill187.py E180_FUSE=1; B=refill365.py; [ "${K361_SLOW:-}" = 1 ] && B=refill187.py
 s=$(KQ_DRY=1 bash $C/k194.sh) && s=$(rep "$s" '$C/go183.py refill179kq.py --base refill187.py' "\$C/kivi358.py refill179kq.py --base $B") || { bad=1; continue; }
 [ "${K365_DRY:-}" = 1 ] && { printf '%s\n' "$s"; continue; }
 ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k365 $j || { echo "$j FAIL"; bad=1; continue; }
 grep "^\[k355\] prompt" $L/${j}_pk.log | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: [1-9][0-9]*, coded at a prompt's end: [1-9]" || { echo "$j FAIL: the exact prompt rule was not at work"; bad=1; }
 [ "${K361_SLOW:-}" = 1 ] || grep -q "^\[t346\]" $L/${j}_pk.log || { echo "$j FAIL: the fast path was not at work"; bad=1; }
 [ "${K361_SLOW:-}" = 1 ] || [ "${E346_OLD:-}" = 1 ] || grep -qE "^\[c365\] cuts: events [1-9].*cuts not taken 0" $L/${j}_pk.log || { echo "$j FAIL: the grouped state cuts were not at work"; bad=1; }
 grep "^\[k183\] launched" $L/${j}_pk.log | grep -q "'fused[_row]*': [1-9]" || { echo "$j FAIL: the new kernels did not run"; bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
