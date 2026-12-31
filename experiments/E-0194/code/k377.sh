#!/bin/bash
# k377.sh SPEC (container aqrl_e187 or kjobhyb2.sh): hy377.py replay SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.log; [ -e $L ] && { echo "$L is on file: not run"; exit 1; }; python3 -u $(dirname $0)/hy377.py replay $1 > $L 2>&1; tail -n 12 $L | cut -c1-1200; grep -q "hy377\] DONE" $L
