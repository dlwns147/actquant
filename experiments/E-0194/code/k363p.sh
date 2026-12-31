#!/bin/bash
# k363p.sh SPEC (container): hy363p.py price SPEC
export KEEP=36 ROWS=${2:-0} OUT=${3:-$1}; L=/SSD/actquant_rloop/E-0191/logs/$OUT.r.log; python3 -u $(dirname $0)/hy363p.py price $1 > $L 2>&1; tail -n 40 $L | cut -c1-900; grep -q "hy363\] DONE" $L
