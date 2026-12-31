#!/bin/bash
# k357.sh SPEC.. (step 355; through gs14c.sh GPU k357.sh SPEC..; = k355.sh + step 346's fast path: prompt files and grouped cuts; joint179f has none) = k300.sh's / k214.sh's / k184.sh's / run179kq.sh's own run text (read, not edited) with kivi355.py: prompt run exact (K, V AND state) and coded once at its end. Driver joint300 | joint214 | joint184 | joint179f. Never replaces a file. K357_DRY=1 prints the text
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; export PYTHONDONTWRITEBYTECODE=1
rep() { case $1 in *"$2"*) printf '%s\n' "${1//"$2"/"$3"}";; *) echo "k357: a script this one reads has changed ($2)" >&2; return 1;; esac; }
for j in "$@"; do
 d=$(python3 -c "import json;print(json.load(open('/SSD/actquant_rloop/E-0191/specs/$j.json'))['driver'])") || { bad=1; continue; }
 unset G353 E346_BASE; case $d in
 joint300) export G353=go300.py BASE300=refill346.py E346_BASE=refill300.py GO300=kivi355.py DRV300=joint300 VER300=verify300.py; s=$(KQ_DRY=1 bash $C/k300.sh) && s=$(rep "$s" '$C/$GO300 refill179kq.py --base $BASE300' '$C/$GO300 refill179kq.py --base $BASE300');;
 joint214) export E346_BASE=refill214.py; s=$(K214_DRY=1 bash $C/k214.sh) && s=$(rep "$s" '$C/refill179kq.py --base refill214.py' '$C/kivi355.py refill179kq.py --base refill346.py');;
 joint184) export E346_BASE=refill184.py; s=$(KQ_DRY=1 bash $C/run179kq.sh) && s=$(rep "$s" '$C/refill179kq.py --base refill179w.py' '$C/kivi355.py refill179kq.py --base refill346.py');;
 joint179f) s=$(KQ_DRY=1 bash $C/run179kq.sh) && s=$(rep "$s" '$C/refill179kq.py --base refill179w.py' '$C/kivi355.py refill179kq.py --base refill179w.py');;
 *) echo "k357: driver $d is not known here"; false;; esac || { bad=1; continue; }
 [ "${K357_DRY:-}" = 1 ] && { printf '%s\n' "$s"; continue; }
 ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k357 $j || { echo "$j FAIL"; bad=1; continue; }
 grep "^\[k355\] prompt" $L/${j}_pk.log | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: [1-9][0-9]*, coded at a prompt's end: [1-9]" || { echo "$j FAIL: the exact prompt rule was not at work"; bad=1; }
 [ $d = joint179f ] || grep -q "^\[t346\]" $L/${j}_pk.log || { echo "$j FAIL: the fast path was not at work"; bad=1; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
