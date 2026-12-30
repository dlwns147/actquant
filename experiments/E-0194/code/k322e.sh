#!/bin/bash
# k322e.sh SPEC (container): hyb322e.py SPEC, log E-0191/logs/SPEC.log
L=/SSD/actquant_rloop/E-0191/logs/$1.log; python3 -u $(dirname $0)/hyb322e.py $1 > $L 2>&1; tail -n 14 $L | cut -c1-600; grep -q "hyb322\] DONE" $L
