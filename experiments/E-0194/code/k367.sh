#!/bin/bash
# k367.sh SPEC.. (step 367; container, through gs14c.sh GPU k367.sh SPEC..) = k361.sh's joint179f case with driver joint367 (2611.38968's own state code + PW): run179kq.sh's run text (read, not edited) with kivi358.py (prompt run exact, coded once at its end) and refill367.py. Never replaces a file. K367_DRY=1 prints the text
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; bad=0; export PYTHONDONTWRITEBYTECODE=1
a='$C/refill179kq.py --base refill179w.py'; b='$C/kivi358.py refill179kq.py --base refill367.py'; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
case $s in *"$a"*) s=${s//"$a"/"$b"};; *) echo "k367: run179kq.sh has changed"; exit 2;; esac
[ "${K367_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
unset G353 E346_BASE E180_FUSE KX355; python3 $C/mkplan367.py >/dev/null || { echo "k367: no plan files"; exit 2; }
for j in "$@"; do
 d=$(python3 -c "import json;d=json.load(open('$A/E-0191/specs/$j.json'));print(d['driver'],d['codec'])") || { bad=1; continue; }
 [ "$d" = "joint367 asym" ] || { echo "k367: $j is not a spec of step 367 ($d)"; bad=1; continue; }
 ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 RF_SLOTS=${RF_SLOTS:-100} bash -c "$s" k367 $j || { echo "$j FAIL"; bad=1; continue; }
 g=$L/${j}_pk.log; grep "^\[k355\] prompt" $g | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: [0-9]+, coded at a prompt's end: [1-9]" || { echo "$j FAIL: the exact prompt rule was not at work"; bad=1; continue; }
 grep "^\[k367\] prompts" $g | grep -qE "hybridquant: [1-9][0-9]* .*looked at [1-9]" || { echo "$j FAIL: the asymmetric code was not at work"; bad=1; continue; }
 grep "^\[k367\]" $g | cut -c1-300; for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $g $L/$j.log; done; exit $bad
