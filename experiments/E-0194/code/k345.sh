#!/bin/bash
# k345.sh SPEC (container): hy345.py replay SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.log; python3 -u $(dirname $0)/hy345.py replay $1 > $L 2>&1; tail -n 12 $L | cut -c1-900; grep -q "hy345\] DONE" $L
