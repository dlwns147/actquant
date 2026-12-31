#!/bin/bash
# k374.sh SPEC.. (container): hy372.py replay of several specs of one model in one batch (HY_TEXTS=0 = as many as fit)
L=/SSD/actquant_rloop/E-0191/logs/$1.log; HY_TEXTS=${HY_TEXTS:-0} python3 -u $(dirname $0)/hy372.py replay "$@" > $L 2>&1; grep -v "Loading weights" $L | tail -n 14 | cut -c1-900; grep -q "hy372\] DONE" $L
