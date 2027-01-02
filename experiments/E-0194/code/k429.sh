#!/bin/bash
# k429.sh SPEC.. (step 429; gs14d.sh GPU k429.sh SPEC..) = k405.sh's run of refill405.py (write rules each, fill, roll; exact-state rows allowed) for the specs of mk429.py: s429 (4 slots), q179u50Y?? (60 slots). Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; X=$A/work/rloop/experiments; bad=0; s=$(KQ_DRY=1 bash $C/k399z.sh) || exit 2
[[ $s == *'^\[x339\]\|'* && $s == *'export E190_LAM=0 '* && $s == *'refill179kq.py --base $BASE300'* ]] || { echo 'k429: k399z.sh has changed'; exit 2; }; s=${s//'^\[x339\]\|'/'^\[x339\]\|^\[r405\]\|'}
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
export PYTHONDONTWRITEBYTECODE=1 GO300=kivi358.py G353=go300.py DRV300=joint300 E300_CHK=1
new() { grep -q "^\[k183\] coded writes: kern207.py / kern300.py" $L/$1.log && grep "^\[k183\] launched" $L/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
go() { # SPEC SLOTS
 BASE300=refill405.py VER300=verify339.py RF_SLOTS=$2 bash -c "$s" k405 $1 && new ${1}_pk || return 1; local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log
 grep "^\[k355\] prompt" $L/${1}_pk.log | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: [1-9][0-9]*, coded at a prompt's end: [1-9]" || { echo "$1: the exact prompt rule was not at work"; r=1; }
 ! python3 -c "import json,sys;sys.exit(not any(r['meta']['wr']=='roll' for r in json.load(open('$A/E-0191/specs/$1.json'))['rows']))" || grep "^\[r405\] roll rows" $L/${1}_pk.log | grep -q ": True$" || { echo "$1: encodes of R1 are not one a token"; r=1; }; return $r; }
for j in "$@"; do case $j in
 s429|[qe]179u50Y[ewrnfxso]|q179u50Y[ewrnfxso][01]) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }; n=$(python3 -c "import json;d=json.load(open('$A/E-0191/specs/$j.json'));print(min(d['mf'],len(d['rows'])))"); go $j ${RF_SLOTS:-$n} || { echo "$j FAIL"; bad=1; };;
 *) echo "k429: $j is not a spec of step 429"; bad=1;; esac; done; exit $bad
