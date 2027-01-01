#!/bin/bash
# gr397.sh (login node): waits for step 397's runs and step 396's Ov at 16K, grades on gs14, prints the frozen reading
cd "$(dirname "$0")"; for r in 5166 5167 5168 5169; do until grep -q '^EXIT' ../runs/r$r/log.txt; do sleep 15; done; tail -n 1 ../runs/r$r/log.txt; done
for c in u v; do for m in end grade; do bash ga397.sh $m 50 $c Oy 2>&1 | tail -1 | cut -c1-200; done; done
until [ -e /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179v50Ov.json ]; do sleep 20; done; sleep 5
python3 pool397.py | tee ../pool397.txt; date
