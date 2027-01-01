#!/bin/bash
# k421.sh rq421 | rq421s (gs14d.sh GPU k421.sh JOB): hy421.py on the 8 long texts of step 417 | on one (smoke)
L=/SSD/actquant_rloop/E-0191/logs/$1.log; [ -e $L ] && { echo "$L is on file: not run"; exit 1; }; case $1 in rq421) s="$(printf 'rq417L_%s ' 0 1 2 3 4 5 6 7)";; rq421s) s=rq417L_4;; *) exit 2;; esac
python3 -u $(dirname $0)/hy421.py run $1 $s > $L 2>&1; cut -c1-700 $L | tail -n 40; grep -q "hy421\] DONE" $L
