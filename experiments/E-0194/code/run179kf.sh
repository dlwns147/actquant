#!/bin/bash
# run179kf.sh SPEC..: run179kq.sh (read when it starts) with the fused state write: go181.py refill179kq.py, E180_FUSE=1. For joint179 (R) and joint179w (Q) only: other drivers never take the hook and stop here
C=$(cd "$(dirname "$0")" && pwd); s=$(KQ_DRY=1 bash $C/run179kq.sh); a='python -u $C/refill179kq.py --base'; [[ $s == *"$a"* ]] || { echo "run179kf: run179kq.sh has changed"; exit 2; }
for j in "$@"; do d=$(python3 -c "import json;print(json.load(open('/SSD/actquant_rloop/E-0191/specs/$j.json'))['driver'])"); case $d in joint179|joint179w);; *) echo "$j: $d has no fused write"; exit 2;; esac; done
s=${s//"$a"/'E180_FUSE=1 python -u $C/go181.py refill179kq.py --base'}
bash -c "$s" run179kf "$@"; r=$?
for j in "$@"; do grep -q "'fused': [1-9]" /SSD/actquant_rloop/E-0191/logs/${j}_pk.log || { echo "$j: no fused write was launched"; r=1; }; done; exit $r
