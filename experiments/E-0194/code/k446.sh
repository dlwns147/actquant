#!/bin/bash
# k446.sh SPEC (through gs14d.sh): hy446.py replay SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.log; [ -e $L ] && { echo "$L is on file: not run"; exit 1; }; python3 -u $(dirname $0)/hy446.py replay $1 > $L 2>&1; tail -n 14 $L | cut -c1-900; grep -q "hy446\] $1 done" $L
