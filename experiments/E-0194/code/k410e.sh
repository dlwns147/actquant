#!/bin/bash
# k410e.sh SPEC (kjobhyb2.sh, through k363t.sh): hy410e.py replay SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.log; [ -e $L ] && { echo "$L is on file: not run"; exit 1; }; python3 -u $(dirname $0)/hy410e.py replay $1 > $L 2>&1; tail -n 40 $L | cut -c1-900; grep -q "hy410\] DONE" $L
