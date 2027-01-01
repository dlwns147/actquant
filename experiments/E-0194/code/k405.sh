#!/bin/bash
# k405.sh SPEC.. (step 405, arm R1; gs14c.sh GPU k405.sh SPEC..) = k399z.sh with refill405.py; specs mk405.py
#  s405       smoke: test405.py unit, the runs s405 (Z1, Z9 and R1 rows) and s405o (Z9 in the places of R1), test405.py tokens -> last line 'test405 PASS' | 'test405 FAIL'. Files of an earlier smoke are moved to b/old405_TIME
#  q179kwR1   103 rows, 35 slots. Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; X=$A/work/rloop/experiments; bad=0; s=$(KQ_DRY=1 bash $C/k399z.sh) || exit 2
[[ $s == *'^\[x339\]\|'* && $s == *'export E190_LAM=0 '* && $s == *'refill179kq.py --base $BASE300'* ]] || { echo 'k405: k399z.sh has changed'; exit 2; }; s=${s//'^\[x339\]\|'/'^\[x339\]\|^\[r405\]\|'}
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
export PYTHONDONTWRITEBYTECODE=1 GO300=kivi358.py G353=go300.py DRV300=joint300 E300_CHK=1
new() { grep -q "^\[k183\] coded writes: kern207.py / kern300.py" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
go() { # SPEC SLOTS
 BASE300=refill405.py VER300=verify339.py RF_SLOTS=$2 bash -c "$s" k405 $1 && new ${1}_pk || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log
 grep "^\[k355\] prompt" $L/${1}_pk.log | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: [1-9][0-9]*, coded at a prompt's end: [1-9]" || { echo "$1: the exact prompt rule was not at work"; r=1; }
 [ $1 = s405o ] || grep "^\[r405\] roll rows" $L/${1}_pk.log | grep -q ": True$" || { echo "$1: encodes of R1 are not one a token"; r=1; }; return $r; }
smoke() {
 local t=$O/old405_$(date +%m%d_%H%M%S) j f; for j in s405 s405o; do for f in $O/$j.jsonl* $O/${j}_pk.jsonl* $L/$j.log $L/${j}_pk.log $L/u405.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/ || return 1; }; done; done
 ( cd $A/E-0191 && export E190_LAM=0 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test405.py unit 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" | tee $L/u405.log | cut -c1-900 ); grep -q "^test405 unit PASS" $L/u405.log || return 1
 go s405 4 && go s405o 4 || return 1; cat $L/u405.log >> $L/s405.log; set -o pipefail; python3 $C/test405.py tokens 2>&1 | tee -a $L/s405.log; }      # gs14c.sh brings back s405.log alone
for j in "$@"; do case $j in
 s405) smoke || bad=1; [ $bad = 0 ] && echo 'test405 PASS' || echo 'test405 FAIL';;
 q179kwR1) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }; go $j ${RF_SLOTS:-35} || { echo "$j FAIL"; bad=1; };;
 *) echo "k405: $j is not a spec of step 405"; bad=1;; esac; done; exit $bad
