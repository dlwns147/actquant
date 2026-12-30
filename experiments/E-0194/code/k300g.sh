#!/bin/bash
# k300g.sh SPEC.. (step 300; through gs14b.sh GPU k300g.sh SPEC..) = k235.sh with a write rule a row (meta.wr): run179kq.sh (text read when it starts, not edited) with refill300p.py (paired replay) under go300.py, --driver joint300, bytes, steps and rules checked by verify300.py
#  s300              smoke: unit test of the kernels, the ring and the width steps (test300.py), s300v on the present path (go207.py, joint207.py), s300 with every check on, then smoke300.py -> 's300 SMOKE PASS'. Files of an earlier smoke are moved to b/old300_TIME
#  q179c50V_f1..8    replay of the real queues (mk300.py), slots = the spec's rows; files as k235.sh, + OUT.s300.npz (rids, rule a row, folds)
# RF_SLOTS overrides the slots. Never replaces a file. A run whose log does not show the new kernels at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; X=$A/work/rloop/experiments; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//python -u \$C\/refill179kq.py --base refill179w.py --driver \$\{h\[4\]\}/python -u \$C\/\$GO300 refill179kq.py --base \$BASE300 --driver \$DRV300}; s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#; s#^chk\(\) \{.*$#chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }#' <<< "$s"); s=${s//'^\[pkv179k\]\|'/'^\[pkv179k\]\|^\[s300\]\|^\[verify\|^\[s207\]\|'}
for w in '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300' 'TRITON_CACHE_DIR=/tmp/triton_all' 'chk() { python3 $C/$VER300 $1 $O/$2.jsonl; }' '^\[s300\]'; do [[ $s == *"$w"* ]] || { echo "k300: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
new() { grep -q "^\[k183\] coded writes: $2" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: $2 did not run"; return 1; }; }
go() { # SPEC KERNEL SLOTS: one run, files under the plain name too
 RF_SLOTS=${RF_SLOTS:-$3} bash -c "$s" k300 $1 && new ${1}_pk "$2" || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log; return $r; }
smoke() {
 local t=$O/old300_$(date +%m%d_%H%M%S) f; for f in $O/s300.jsonl* $O/s300_pk.jsonl* $O/s300v.jsonl* $O/s300v_pk.jsonl* $L/s300.log $L/s300_pk.log $L/s300v.log $L/s300v_pk.log $L/u300.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/ || return 1; }; done
 ( cd $A/E-0191 && export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test300.py 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" | tee $L/u300.log | cut -c1-1200 ); grep -q "^test300 unit PASS" $L/u300.log || return 1
 export FULL179_CHECK=1 J115_CHK=1 W179_ROWS=3 W179_LAYERS=0,7
 BASE300=refill285p.py GO300=go207.py DRV300=joint207 VER300=verify207.py; export E285_CRC=1; go s300v kern207.py 8 || return 1; unset E285_CRC
 BASE300=refill300p.py GO300=go300.py DRV300=joint300 VER300=verify300.py; export E300_CRC=1 E300_CHK=1; go s300 "kern207.py / kern300.py" 8 || return 1
 python3 $C/smoke300.py; }
export PYTHONDONTWRITEBYTECODE=1 GO300=go300.py DRV300=joint300 VER300=verify300.py BASE300=refill300p.py
for j in "$@"; do case $j in
 s300) smoke && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; bad=1; };;
 q179c50V_f[1-8]|q179c50V_fG[1-8]) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
  go $j "kern207.py / kern300.py" "" || { echo "$j FAIL"; bad=1; };;
 *) echo "k300: $j is not a spec of step 300"; bad=1;; esac; done; exit $bad
