#!/bin/bash
# k323p.sh SPEC [ROWS [OUT]] (container): hy323p.py price SPEC (first ROWS texts only, written under the name OUT)
export ROWS=${2:-0} OUT=${3:-$1}; L=/SSD/actquant_rloop/E-0191/logs/$OUT.new.log; python3 -u $(dirname $0)/hy323p.py price $1 > $L 2>&1; tail -n 40 $L | cut -c1-900; grep -q "hy322\] DONE" $L
