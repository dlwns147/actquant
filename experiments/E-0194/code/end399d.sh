#!/bin/bash
# end399d.sh R1 .. R8 (host; step 399 d): waits for the eight runs of arm Of, then the counters (kr1, kr6) and, after the end rule and the grade of the three main cells, the pooled reading. Writes read399d.txt once, complete
cd "$(dirname "$0")"; bad=0
for r in "$@"; do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 15; done; l=$(grep -E '^(EXIT|CANCELLED)' ../runs/r$r/log.txt | tail -n 1); echo "r$r $l"; [[ $l == "EXIT 0"* ]] || bad=1; done
[ $bad = 0 ] || { echo "a run failed: nothing read"; exit 1; }
sleep 15; for c in "60 u" "50 u" "50 r"; do for m in end grade; do echo "$m $c"; bash ga399d.sh $m $c Of | tail -n 3 | cut -c1-400; done; done
{ echo "counters .50"; python3 read399d.py kr1; echo "counters .60"; python3 read399d.py kr6; echo "main cells"; python3 read399d.py main; } 2>&1 | tee ../read399d.txt; date
