#!/bin/bash
# end406b.sh (host; step 406): waits for r5254 .. r5267, grades, frozen reading -> read406.txt
cd "$(dirname "$0")"; B=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b
for r in $(seq 5254 5267); do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 20; done; done; sleep 15
S="u50Ot u50Ou u50Om r50Ot r50Ou r50Om r50Ov"
bash place406.sh $(for c in $S; do echo q179${c}0 q179${c}1; done)
for c in $S; do for k in 0 1; do [ -s $B/q179$c$k.jsonl ] || { echo "$c$k missing: nothing read"; exit 1; }; done; done
for c in $S; do a="50 ${c:0:1} ${c:3}"; for m in end grade; do echo "$m $a: $(bash ga406.sh $m $a | tail -n 1 | cut -c1-200)"; done; done
python3 read406.py 2>&1 | tee ../read406.txt; date
