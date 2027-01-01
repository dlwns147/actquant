#!/bin/bash
# k399d.sh SPEC.. (step 399 d; gs14d.sh GPU k399d.sh SPEC..) = k358.sh's run of driver joint300 (prompt exact, prompt files, grouped cuts) with the PLAIN codec and no write correction for both write rules (go399.py, d399.py, refill399d.py). Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; export PYTHONDONTWRITEBYTECODE=1 E371_PLAIN=1 E399_RULE=1 G353=go399.py E346_BASE=refill399d.py GO300=kivi358.py BASE300=refill346.py DRV300=joint300 VER300=verify300.py
s=$(KQ_DRY=1 bash $C/k300.sh) || exit 2; for w in 'export E190_LAM=32 ' '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300'; do [[ $s == *"$w"* ]] || { echo "k399d: k300.sh has changed ($w)"; exit 2; }; done; s=${s//'export E190_LAM=32 '/'export E190_LAM=0 '}
for j in "$@"; do ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 n=100; [ $j = s399d ] && n=4   # never more slots than rows: the engine's modules are read with the first number (r5199 to r5201)
 RF_SLOTS=${RF_SLOTS:-$n} bash -c "$s" k399d $j || { echo "$j FAIL"; bad=1; continue; }
 g=$L/${j}_pk.log; ok=1; no() { echo "$j FAIL: $1"; bad=1; ok=0; }
 grep "^\[k355\] prompt" $g | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: [1-9][0-9]*, coded at a prompt's end: [1-9]" || no "the exact prompt rule was not at work"
 grep -q "^\[t346\]" $g || no "the fast path was not at work"
 grep -qE "^\[d399\] plain codec.* launches [1-9][0-9]*, at 2 bit [1-9][0-9]*, with a dither 0 " $g || no "not the plain codec"
 grep "^\[br190\] rsr:" $g | grep -qv "codes changed 0\.0000," && no "read-shaped rounding changed codes"
 [ $ok = 1 ] || continue; for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $g $L/$j.log; done; exit $bad
