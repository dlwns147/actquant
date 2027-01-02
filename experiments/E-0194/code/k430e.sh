#!/bin/bash
# k430e.sh SPEC (through gs14d.sh): hy430.py replay SPEC
export EAGER=1; L=/SSD/actquant_rloop/E-0191/logs/$1.log; [ -e $L ] && { echo "$L is on file: not run"; exit 1; }; python3 -u $(dirname $0)/hy430.py replay $1 > $L 2>&1; tail -n 14 $L | cut -c1-900; grep -q "hy430\] DONE" $L
