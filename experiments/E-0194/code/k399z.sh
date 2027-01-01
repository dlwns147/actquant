#!/bin/bash
# k399z.sh SPEC.. (step 399 b; gs14c.sh GPU k399z.sh SPEC..) = k339.sh with refill399z.py (constants zero), prompt exact (kivi358.py), E190_LAM=0; specs mk399z.py
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/k300.sh) || exit 2; [[ $s == *'export E190_LAM=32 '* ]] || { echo 'k399z: lam line changed'; exit 2; }; s=${s//'export E190_LAM=32 '/'export E190_LAM=0 '}
s=${s//'^\[s300\]\|'/'^\[s300\]\|^\[s300e\]\|^\[x339\]\|'}
for w in '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300' 'chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }' '^\[x339\]'; do [[ $s == *"$w"* ]] || { echo "k339: k300.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
export PYTHONDONTWRITEBYTECODE=1 GO300=kivi358.py G353=go300.py DRV300=joint300 E300_CHK=1
new() { grep -q "^\[k183\] coded writes: kern207.py / kern300.py" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
go() { # SPEC SLOTS BASE VERIFY
 BASE300=$3 VER300=$4 RF_SLOTS=$2 bash -c "$s" k339 $1 && new ${1}_pk || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log; return $r; }
for j in "$@"; do case $j in
 s399z|q179kwZ1|q179kwZ9|q179kwE1|q179kwEX) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
  n=35; [ $j = s399z ] && n=4; go $j ${RF_SLOTS:-$n} refill399z.py verify339.py || { echo "$j FAIL"; bad=1; continue; }
  grep "^\[k355\] prompt" $L/${j}_pk.log | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: [1-9][0-9]*, coded at a prompt's end: [1-9]" || { echo "$j FAIL: the exact prompt rule was not at work"; bad=1; };;
 *) echo "k399z: $j is not a spec of step 399 b"; bad=1;; esac; done; exit $bad
