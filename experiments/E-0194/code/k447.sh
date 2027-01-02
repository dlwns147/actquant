#!/bin/bash
# k447.sh SPEC..: hy447.py replay, one after another on one card
for s in "$@"; do L=/SSD/actquant_rloop/E-0191/logs/$s.log; [ -e $L ] && { echo "$L is on file: not run"; exit 1; }; python3 -u $(dirname $0)/hy447.py replay $s > $L 2>&1; tail -n 12 $L | cut -c1-900; grep -q "hy447\] DONE" $L || exit 1; done
