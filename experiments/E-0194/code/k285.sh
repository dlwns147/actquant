#!/bin/bash
# k285.sh SPEC.. (step 285; through gs14b.sh GPU k285.sh SPEC..) = k235.sh for state heads over (bits, key rows kept): run179kq.sh (text read when it starts, not edited) with refill285p.py (paired replay) or refill285.py (free generation) under go285.py, always --driver joint285 whatever the spec's head names, bytes and steps checked by verify285.py
#  s285              smoke: unit test of the kernels and cuts (test285.py), s285v on the present path (go207.py, joint207.py), s285 with every check on, then smoke285.py -> 's285 SMOKE PASS'. Files of an earlier smoke are moved to b/old285_TIME
#  q179c50V_h285_*   replay of the real queues (mk285.py), slots = the spec's rows; files as k235.sh, + OUT.s285.npz (steps: row, token, head, bits, rows)
#  q179?50W*         free generation in 100 slots. Only a spec whose tables have "w" and whose head has "by": q179?50W0, W1 on file are those of step 224 and are refused
# RF_SLOTS overrides the slots. Never replaces a file. A run whose log does not show the new kernels at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; SP=$A/E-0191/specs; X=$A/work/rloop/experiments; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//python -u \$C\/refill179kq.py --base refill179w.py --driver \$\{h\[4\]\}/python -u \$C\/\$GO285 refill179kq.py --base \$BASE285 --driver \$DRV285}; s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#; s#^chk\(\) \{.*$#chk() { python3 $C/$VER285 $1 $O/$2.jsonl; }#' <<< "$s"); s=${s//'^\[pkv179k\]\|'/'^\[pkv179k\]\|^\[s285\]\|^\[j285\]\|^\[s207\]\|'}
for w in '$C/$GO285 refill179kq.py --base $BASE285 --driver $DRV285' 'TRITON_CACHE_DIR=/tmp/triton_all' 'chk() { python3 $C/$VER285 $1 $O/$2.jsonl; }' '^\[s285\]'; do [[ $s == *"$w"* ]] || { echo "k285: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
new() { grep -q "^\[k183\] coded writes: $2" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: $2 did not run"; return 1; }; }
go() { # SPEC KERNEL: one run, files under the plain name too
 RF_SLOTS=${RF_SLOTS:-$3} bash -c "$s" k285 $1 && new ${1}_pk $2 || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log; return $r; }
smoke() {
 local t=$O/old285_$(date +%m%d_%H%M%S) f; for f in $O/s285.jsonl* $O/s285_pk.jsonl* $O/s285v.jsonl* $O/s285v_pk.jsonl* $L/s285.log $L/s285_pk.log $L/s285v.log $L/s285v_pk.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/ || return 1; }; done
 ( cd $A/E-0191 && export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test285.py 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" | tee $L/u285.log | cut -c1-1200 ); grep -q "^test285 unit PASS" $L/u285.log || return 1
 export FULL179_CHECK=1 J115_CHK=1 W179_ROWS=3 W179_LAYERS=0,7 E285_CRC=1 BASE285=refill285p.py
 GO285=go207.py DRV285=joint207 VER285=verify207.py; go s285v kern207.py 8 || return 1
 GO285=go285.py DRV285=joint285 VER285=verify285.py; go s285 kern285.py 8 || return 1
 python3 $C/smoke285.py; }
export PYTHONDONTWRITEBYTECODE=1 GO285=go285.py DRV285=joint285 VER285=verify285.py BASE285
for j in "$@"; do case $j in
 s285) smoke && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; bad=1; };;
 q179c50V_h285_*|q179?50W*) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
  python3 -c "import json,sys;d=json.load(open('$SP/$j.json'));sys.exit(not('by' in d and any('w' in e for x in d['rows'] for _,e in x['meta']['tab'])))" || { echo "$j: not a spec of (bits, key rows)"; bad=1; continue; }
  case $j in *_h285_*) BASE285=refill285p.py n=;; *) BASE285=refill285.py n=100;; esac; go $j kern285.py "$n" || { echo "$j FAIL"; bad=1; };;
 *) echo "k285: $j is not a spec of step 285"; bad=1;; esac; done; exit $bad
