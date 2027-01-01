#!/bin/bash
# end407b.sh (host; step 407): waits for r5268 .. r5273, grades, frozen reading -> read407.txt
cd "$(dirname "$0")"; B=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b
for r in $(seq 5268 5273); do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 20; done; done; sleep 15
bash place407.sh q179r50Oz0 q179r50Oz1 q179u50Oz0 q179u50Oz1 q179v50Oz0 q179v50Oz1
for c in r50Oz u50Oz v50Oz; do for k in 0 1; do [ -s $B/q179$c$k.jsonl ] || { echo "$c$k missing: nothing read"; exit 1; }; done; done
for c in r u v; do for m in end grade; do echo "$m $c: $(bash ga407.sh $m 50 $c Oz | tail -n 1 | cut -c1-200)"; done; done
python3 read407.py 2>&1 | tee ../read407.txt; date
