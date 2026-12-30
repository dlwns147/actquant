#!/bin/bash
# k300e.sh SPEC.. (step 300 b; through gs14b.sh GPU k300e.sh SPEC..) = k300.sh with refill300e.py (paired replay with an exact-state reference; --driver joint300, go300.py, verify300.py)
#  s300e             smoke: s300e (exact row beside R, X, F, G, U, every check on) and s300ev (no exact row), then smoke300e.py -> 's300e SMOKE PASS'. Files of an earlier smoke are moved to b/old300e_TIME
#  q179c50V_fE1..8   replay (mk300e.py): q179c50V_fG1..8 + an exact row a group; files as k300.sh + OUT.sxe.npz (laws against the exact row), OUT.s300e.npz (encodes of the exact rows: 0)
# RF_SLOTS overrides the slots. Never replaces a file. A run whose log does not show the new kernels at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; X=$A/work/rloop/experiments; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//python -u \$C\/refill179kq.py --base refill179w.py --driver \$\{h\[4\]\}/python -u \$C\/\$GO300 refill179kq.py --base \$BASE300 --driver \$DRV300}; s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#; s#^chk\(\) \{.*$#chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }#' <<< "$s"); s=${s//'^\[pkv179k\]\|'/'^\[pkv179k\]\|^\[s300\]\|^\[s300e\]\|^\[verify\|^\[s207\]\|'}
for w in '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300' 'TRITON_CACHE_DIR=/tmp/triton_all' 'chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }' '^\[s300\]'; do [[ $s == *"$w"* ]] || { echo "k300e: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
new() { grep -q "^\[k183\] coded writes: $2" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: $2 did not run"; return 1; }; }
go() { # SPEC KERNEL SLOTS: one run, files under the plain name too
 RF_SLOTS=${RF_SLOTS:-$3} bash -c "$s" k300 $1 && new ${1}_pk "$2" || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log; return $r; }
smoke() {
 local t=$O/old300e_$(date +%m%d_%H%M%S) f; for f in $O/s300e.jsonl* $O/s300e_pk.jsonl* $O/s300ev.jsonl* $O/s300ev_pk.jsonl* $L/s300e.log $L/s300e_pk.log $L/s300ev.log $L/s300ev_pk.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/ || return 1; }; done
 export FULL179_CHECK=1 J115_CHK=1 W179_ROWS=3 W179_LAYERS=0,7 E300_CHK=1
 go s300ev "kern207.py / kern300.py" 6 || return 1; go s300e "kern207.py / kern300.py" 6 || return 1
 python3 $C/smoke300e.py; }
export PYTHONDONTWRITEBYTECODE=1 GO300=go300.py DRV300=joint300 VER300=verify300.py BASE300=refill300e.py
for j in "$@"; do case $j in
 s300e) smoke && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; bad=1; };;
 q179c50V_fE[1-8]) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
  go $j "kern207.py / kern300.py" "" || { echo "$j FAIL"; bad=1; };;
 *) echo "k300e: $j is not a spec of step 300 b"; bad=1;; esac; done; exit $bad
