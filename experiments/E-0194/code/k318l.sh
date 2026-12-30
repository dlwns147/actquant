#!/bin/bash
# k318l.sh (step 318: k317f.sh for arm L, forced text of G first)  = k317f.sh SPEC.. (step 317 e; through gs14c.sh GPU k317f.sh SPEC..) = k306f.sh (FREE generation) with refill317f.py (a write period a state head), verify317.py: the run script k300.sh composes (read, not edited)
#  q179k?<cap>Q|P, q179lg<cap>Q|P      specs of mk317e.py f, 100 slots (RF_SLOTS overrides); files as k306f.sh + OUT.s317.npz (steps of fill heads)
# Never replaces a file. A run whose log does not show the new kernels at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/k300.sh) || exit 2
s=${s//'^\[s300\]\|'/'^\[s300\]\|^\[s317\]\|'}
for w in '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300' 'chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }' '^\[s317\]'; do [[ $s == *"$w"* ]] || { echo "k317f: k300.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
export PYTHONDONTWRITEBYTECODE=1 BASE300=refill317f.py GO300=go300.py DRV300=joint300 VER300=verify317.py
new() { grep -q "^\[k183\] coded writes: kern207.py / kern300.py" $L/$1.log && grep -q "^\[s317\] kern317.py" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
go() { # SPEC SLOTS
 RF_SLOTS=$2 bash -c "$s" k300f $1 && new ${1}_pk || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log; return $r; }
for j in "$@"; do case $j in
 q179k[ad][0-9]L) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
  go $j ${RF_SLOTS:-100} || { echo "$j FAIL"; bad=1; };;
 *) echo "k318l: $j is not a spec of step 317 e"; bad=1;; esac; done; exit $bad
