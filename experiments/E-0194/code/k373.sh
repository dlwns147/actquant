#!/bin/bash
# k373.sh SPEC (container aqrl_e187 or kjobhyb2.sh): hy373.py replay SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.log; python3 -u $(dirname $0)/hy373.py replay $1 > $L 2>&1; tail -n 12 $L | cut -c1-1200; grep -q "hy373\] DONE" $L
