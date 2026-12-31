#!/bin/bash
# k363q.sh SPEC (container): hy363q.py replay SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.log; python3 -u $(dirname $0)/hy363q.py replay $1 > $L 2>&1; tail -n 12 $L | cut -c1-900; grep -q "hy363\] DONE" $L
