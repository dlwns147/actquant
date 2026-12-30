#!/bin/bash
# k306f.sh = k300f.sh for the spec names of steps 306, 307. k300f.sh SPEC.. (step 300; through gs14c.sh GPU k300f.sh SPEC..) = FREE generation with a write rule a row: the run script k300.sh composes (read, not edited) with refill300.py under go300.py, --driver joint300, bytes, steps and rules checked by verify300.py
#  s300f                               smoke: 8 rows (fill | each) in 4 slots, 640 to 900 new tokens, then smoke300f.py -> 's300f SMOKE PASS'. Files of an earlier smoke are moved to b/old300f_TIME
#  q179t69??, q179[ab][56]0??[01]      specs of mk300f.py, 100 slots (RF_SLOTS overrides); files as k194.sh, + OUT.s300.npz (rids, rule a row, folds), OUT.s207.npz (steps of heads)
# Never replaces a file. A run whose log does not show the new kernels at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/k300.sh) || exit 2
for w in '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300' 'chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }'; do [[ $s == *"$w"* ]] || { echo "k300f: k300.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
export PYTHONDONTWRITEBYTECODE=1 BASE300=refill300.py GO300=go300.py DRV300=joint300 VER300=verify300.py
new() { grep -q "^\[k183\] coded writes: kern207.py / kern300.py" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
go() { # SPEC SLOTS
 RF_SLOTS=$2 bash -c "$s" k300f $1 && new ${1}_pk || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log; return $r; }
for j in "$@"; do case $j in
 s300f) t=$O/old300f_$(date +%m%d_%H%M%S); for f in $O/s300f.jsonl* $O/s300f_pk.jsonl* $L/s300f.log $L/s300f_pk.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/; }; done
  go s300f 4 && python3 $C/smoke300f.py && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; bad=1; };;
 q179k[a-z][0-9]G|q179lg[0-9]G) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
  go $j ${RF_SLOTS:-100} || { echo "$j FAIL"; bad=1; };;
 *) echo "k300f: $j is not a spec of step 300"; bad=1;; esac; done; exit $bad
