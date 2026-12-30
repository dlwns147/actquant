#!/bin/bash
# kfa320.sh SPEC.. (through gs14c.sh GPU kfa320.sh SPEC) = k306f.sh for q179f{a,b}aGfa320 (arm G of step 306 with forced history): the run script k300.sh composes (read, not edited) with refill300.py under go300.py, --driver joint300, checked by verify300.py. Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/k300.sh) || exit 2
for w in '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300' 'chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }'; do [[ $s == *"$w"* ]] || { echo "kfa320: k300.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
export PYTHONDONTWRITEBYTECODE=1 BASE300=refill300.py GO300=go300.py DRV300=joint300 VER300=verify300.py
new() { grep -q "^\[k183\] coded writes: kern207.py / kern300.py" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
for j in "$@"; do
 [[ $j == q179f[ab]aGfa320 ]] || { echo "kfa320: $j is not a spec of this reading"; bad=1; continue; }
 ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" kfa320 $j && new ${j}_pk || { echo "$j FAIL"; bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
