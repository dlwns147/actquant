#!/bin/bash
# k318s3.sh = k317e.sh for q179c50V_fM1..4 (step 318 s). SPEC.. (step 317 e; through gs14b.sh GPU k317e.sh SPEC..) = k300e.sh (paired replay with an exact-state reference) with refill317.py (a write period a state head), verify317.py
#  u317               unit test of the kernel and the steps (test317.py), no model -> 'u317 UNIT PASS'
#  s317e              smoke: s317ev (present path: refill300e.py, kern300.py) and s317e (refill317.py, the Q row), every check on, then smoke317.py -> 's317e SMOKE PASS'. Files of an earlier smoke are moved to b/old317e_TIME
#  q179c50V_fQ1..8    replay (mk317e.py replay): rows E, R, G, Q; files as k300e.sh + OUT.s317.npz (steps of fill heads)
# RF_SLOTS overrides the slots. Never replaces a file. A run whose log does not show the new kernels at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; X=$A/work/rloop/experiments; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//python -u \$C\/refill179kq.py --base refill179w.py --driver \$\{h\[4\]\}/python -u \$C\/\$GO300 refill179kq.py --base \$BASE300 --driver \$DRV300}; s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#; s#^chk\(\) \{.*$#chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }#' <<< "$s"); s=${s//'^\[pkv179k\]\|'/'^\[pkv179k\]\|^\[s300\]\|^\[s300e\]\|^\[s317\]\|^\[verify\|^\[s207\]\|'}
for w in '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300' 'TRITON_CACHE_DIR=/tmp/triton_all' 'chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }' '^\[s300\]' '^\[s317\]'; do [[ $s == *"$w"* ]] || { echo "k317e: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
new() { grep -q "^\[k183\] coded writes: $2" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: $2 did not run"; return 1; }; }
go() { # SPEC KERNEL SLOTS: one run, files under the plain name too
 RF_SLOTS=${RF_SLOTS:-$3} bash -c "$s" k300 $1 && new ${1}_pk "$2" || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log; return $r; }
at317() { grep -q "^\[s317\] kern317.py" $L/$1.log || { echo "$1: kern317.py did not run"; return 1; }; }
unit() {
 [ -e $L/u317.log ] && { mv $L/u317.log $L/u317_$(date +%m%d_%H%M%S).log || return 1; }
 ( cd $A/E-0191 && export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test317.py 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" | tee $L/u317.log | cut -c1-1200 ); grep -q "^test317 unit PASS" $L/u317.log; }
smoke() {
 local t=$O/old317e_$(date +%m%d_%H%M%S) f; for f in $O/s317e.jsonl* $O/s317e_pk.jsonl* $O/s317ev.jsonl* $O/s317ev_pk.jsonl* $L/s317e.log $L/s317e_pk.log $L/s317ev.log $L/s317ev_pk.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/ || return 1; }; done
 export FULL179_CHECK=1 J115_CHK=1 W179_ROWS=3 W179_LAYERS=0,7 E300_CHK=1 E300_CRC=1
 BASE300=refill300e.py VER300=verify300.py; go s317ev "kern207.py / kern300.py" 7 || return 1
 BASE300=refill317.py VER300=verify317.py; go s317e "kern207.py / kern300.py" 7 && at317 s317e_pk || return 1
 python3 $C/smoke317.py; }
export PYTHONDONTWRITEBYTECODE=1 GO300=go300.py DRV300=joint300 VER300=verify317.py BASE300=refill317.py
for j in "$@"; do case $j in
 u317) unit && echo "$j UNIT PASS" || { echo "$j UNIT FAIL"; bad=1; };;
 s317e) smoke && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; bad=1; };;
 q179c50V_fM[1-4]) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
  go $j "kern207.py / kern300.py" "" && at317 ${j}_pk || { echo "$j FAIL"; bad=1; };;
 *) echo "k317e: $j is not a spec of step 317 e"; bad=1;; esac; done; exit $bad
