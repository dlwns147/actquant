#!/bin/bash
# k344.sh = k339b.sh for the new texts of step 344 (mk344.py). k339.sh for the specs with a carrier row (mk339b.py). k339.sh SPEC.. (step 339; through gs14c.sh GPU k339.sh SPEC..) = k300.sh (its run script, read, not edited) with refill339.py under go300.py, --driver joint300, checked by verify339.py: rows with exact state and / or exact KV (mk339.py)
#  s339                             smoke: s339o (two C8 rows, the OLD program refill300.py), s339c (the same, refill339.py), s339 (8 rows of all four kinds in 4 slots, refill339.py), ref339.py, smoke339.py -> 's339 SMOKE PASS'. Files of an earlier smoke are moved to b/old339_TIME
#  q179kvEE | E8 | Z4 | C8          100 rows, 34 slots in all four (RF_SLOTS overrides: keep it the same for all)
# Files as k306f.sh: b/SPEC_pk.jsonl* linked to b/SPEC.jsonl*, logs/SPEC.log; + OUT.s300e.npz (exact state), OUT.x339.npz (exact KV). Never replaces a file. A run whose log does not show the new kernels at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/k300.sh) || exit 2
s=${s//'^\[s300\]\|'/'^\[s300\]\|^\[s300e\]\|^\[x339\]\|'}
for w in '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300' 'chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }' '^\[x339\]'; do [[ $s == *"$w"* ]] || { echo "k339: k300.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
export PYTHONDONTWRITEBYTECODE=1 GO300=go300.py DRV300=joint300 E300_CHK=1
new() { grep -q "^\[k183\] coded writes: kern207.py / kern300.py" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
go() { # SPEC SLOTS BASE VERIFY
 BASE300=$3 VER300=$4 RF_SLOTS=$2 bash -c "$s" k339 $1 && new ${1}_pk || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log; return $r; }
smoke() {
 local t=$O/old339_$(date +%m%d_%H%M%S) j f; for j in s339o s339c s339; do for f in $O/$j.jsonl* $O/${j}_pk.jsonl* $L/$j.log $L/${j}_pk.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/ || return 1; }; done; done
 [ -e $O/s339.ref339.json ] && { mkdir -p $t; mv $O/s339.ref339.json $t/ || return 1; }
 go s339o 2 refill300.py verify300.py || return 1; go s339c 2 refill339.py verify339.py || return 1; go s339 4 refill339.py verify339.py || return 1
 ( cd $A/E-0191 || exit 1; python -u $C/ref339.py s339 > $L/ref339_$(date +%m%d_%H%M%S).log 2>&1 || { tail -n 30 "$(ls -t $L/ref339_*.log | head -1)" | cut -c1-400; exit 1; }
  grep "^\[ref339\]" "$(ls -t $L/ref339_*.log | head -1)" | tee -a $L/s339.log; set -o pipefail; python3 $C/smoke339.py 2>&1 | tee -a $L/s339.log ); }
for j in "$@"; do case $j in
 s339) smoke && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; bad=1; };;
 q179kyEF|q179kyZF|q179kyE8|q179kyC8) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
  case $j in *F) n=35;; *) n=34;; esac; go $j ${RF_SLOTS:-$n} refill339.py verify339.py || { echo "$j FAIL"; bad=1; };;
 *) echo "k339: $j is not a spec of step 339"; bad=1;; esac; done; exit $bad
