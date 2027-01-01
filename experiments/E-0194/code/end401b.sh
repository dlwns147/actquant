#!/bin/bash
# end401b.sh (host; step 401) = end401.sh, with the 8-bit runs taken through place401.sh -> read401.txt
cd "$(dirname "$0")"; bad=0; B=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b
for r in $(seq 5217 5233); do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 15; done; done; sleep 15
bash place401.sh q179r50O80 q179r50O81 q179u50O80 q179u50O81 q179kr1O8 || bad=1
for c in r50O4 r50O5 r50O6 r50O8 u50O4 u50O6 u50O8; do for k in 0 1; do [ -s $B/q179$c$k.jsonl ] || { echo "$c$k missing"; bad=1; }; done; done; for a in O4 O6 O8; do [ -s $B/q179kr1$a.jsonl ] || { echo "kr1$a missing"; bad=1; }; done
[ $bad = 0 ] || { echo "not all there: nothing read"; exit 1; }
for a in "50 u O4" "50 u O6" "50 u O8" "50 r O4" "50 r O5" "50 r O6" "50 r O8"; do for m in end grade; do echo "$m $a: $(bash ga401.sh $m $a | tail -n 1 | cut -c1-200)"; done; done
{ echo counters; python3 read401.py kr1; echo "main cells"; python3 read401.py main; } 2>&1 | tee ../read401.txt; date
