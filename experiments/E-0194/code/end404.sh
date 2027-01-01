#!/bin/bash
# end404.sh (host; step 404): waits for r5244 .. r5251, grades, frozen reading -> read404.txt
cd "$(dirname "$0")"; B=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b
for r in $(seq 5244 5251); do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 15; done; done; sleep 15
for c in u50Oj u50Ol r50Oj r50Ol; do for k in 0 1; do [ -s $B/q179$c$k.jsonl ] || { echo "$c$k missing: nothing read"; exit 1; }; done; done
for a in "50 u Oj" "50 u Ol" "50 r Oj" "50 r Ol"; do for m in end grade; do echo "$m $a: $(bash ga404.sh $m $a | tail -n 1 | cut -c1-200)"; done; done
python3 read404.py 2>&1 | tee ../read404.txt; date
