#!/bin/bash
# k322lo.sh SPEC (container): hy322lo.py price SPEC (SPEC starts with pr) or replay SPEC
L=/SSD/actquant_rloop/E-0191/logs/$1.log; case $1 in pr*) m=price;; *) m=replay;; esac; python3 -u $(dirname $0)/hy322lo.py $m $1 > $L 2>&1; tail -n 12 $L | cut -c1-900; grep -q "hy322\] DONE" $L
