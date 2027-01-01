#!/bin/bash
# gr396.sh (login node): waits for step 396's runs, grades them on gs14, prints the frozen reading
cd "$(dirname "$0")"; w(){ for r in "$@"; do until grep -q '^EXIT' ../runs/r$r/log.txt; do sleep 15; done; tail -n 1 ../runs/r$r/log.txt; done; }
w 5156 5157 5158 5159; for a in Ox Ow; do for m in end grade; do bash ga396.sh $m 50 u $a 2>&1 | tail -1 | cut -c1-200; done; done
w 5160 5161 5162 5163 5164 5165; for a in Ox Ov Ow; do for m in end grade; do bash ga396.sh $m 50 v $a 2>&1 | tail -1 | cut -c1-200; done; done
python3 pool396.py | tee ../pool396.txt; date
