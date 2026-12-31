#!/bin/bash
# k394.sh SPEC (container aqrl_e187 or kjobhyb2.sh): hy394b.py replay SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.log; python3 -u $(dirname $0)/hy394b.py replay $1 > $L 2>&1; tail -n 12 $L | cut -c1-1200; grep -q "hy394\] DONE" $L
