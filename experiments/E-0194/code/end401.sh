#!/bin/bash
# end401.sh (host; step 401): waits for r5217 .. r5233, then the counters, the grade of both main cells and the frozen reading -> read401.txt
cd "$(dirname "$0")"; bad=0
for r in $(seq 5217 5233); do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 15; done; l=$(grep -E '^(EXIT|CANCELLED)' ../runs/r$r/log.txt | tail -n 1); [[ $l == "EXIT 0"* ]] || { echo "r$r $l"; bad=1; }; done
[ $bad = 0 ] || { echo "a run failed: nothing read"; exit 1; }
sleep 15; for a in "50 u O4" "50 u O6" "50 u O8" "50 r O4" "50 r O5" "50 r O6" "50 r O8"; do for m in end grade; do echo "$m $a: $(bash ga401.sh $m $a | tail -n 1 | cut -c1-200)"; done; done
{ echo counters; python3 read401.py kr1; echo "main cells"; python3 read401.py main; } 2>&1 | tee ../read401.txt; date
