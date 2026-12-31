#!/bin/bash
# k323s.sh SPEC [ROWS [OUT]] (container): hy323r.py price SPEC (first ROWS texts only, written under the name OUT)
export KEEP=36 ROWS=${2:-0} OUT=${3:-$1}; L=/SSD/actquant_rloop/E-0191/logs/$OUT.r.log; python3 -u $(dirname $0)/hy323r.py price $1 > $L 2>&1; tail -n 40 $L | cut -c1-900; grep -q "hy322\] DONE" $L
