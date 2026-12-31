#!/bin/bash
# k353.sh SPEC.. (step 353; through gs14c.sh GPU k353.sh SPEC..) = k300.sh's / k214.sh's / k184.sh's / run179kq.sh's own run text (read, not edited) with kivi353.py: prompt read with exact K and V. Driver joint300 | joint214 | joint184 | joint179f. Never replaces a file. K353_DRY=1 prints the text
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; export PYTHONDONTWRITEBYTECODE=1
rep() { case $1 in *"$2"*) printf '%s\n' "${1//"$2"/"$3"}";; *) echo "k353: a script this one reads has changed ($2)" >&2; return 1;; esac; }
for j in "$@"; do
 d=$(python3 -c "import json;print(json.load(open('/SSD/actquant_rloop/E-0191/specs/$j.json'))['driver'])") || { bad=1; continue; }
 unset G353; case $d in
 joint300) export G353=go300.py BASE300=refill300.py GO300=kivi353.py DRV300=joint300 VER300=verify300.py; s=$(KQ_DRY=1 bash $C/k300.sh) && s=$(rep "$s" '$C/$GO300 refill179kq.py --base $BASE300' '$C/$GO300 refill179kq.py --base $BASE300');;
 joint214) s=$(K214_DRY=1 bash $C/k214.sh) && s=$(rep "$s" '$C/refill179kq.py --base refill214.py' '$C/kivi353.py refill179kq.py --base refill214.py');;
 joint184) s=$(KQ_DRY=1 bash $C/run179kq.sh) && s=$(rep "$s" '$C/refill179kq.py --base refill179w.py' '$C/kivi353.py refill179kq.py --base refill184.py');;
 joint179f) s=$(KQ_DRY=1 bash $C/run179kq.sh) && s=$(rep "$s" '$C/refill179kq.py --base refill179w.py' '$C/kivi353.py refill179kq.py --base refill179w.py');;
 *) echo "k353: driver $d is not known here"; false;; esac || { bad=1; continue; }
 [ "${K353_DRY:-}" = 1 ] && { printf '%s\n' "$s"; continue; }
 ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k353 $j || { echo "$j FAIL"; bad=1; continue; }
 grep "^\[k353\] prompt" $L/${j}_pk.log | grep -qv ": 0$" || { echo "$j FAIL: the exact prompt rule was not at work"; bad=1; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
