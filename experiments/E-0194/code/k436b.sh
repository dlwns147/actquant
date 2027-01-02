#!/bin/bash
# k436b.sh SPEC (through gs14d.sh): hy436.py replay SPEC; log SPEC.h436.log is copied to SPEC.log, which gs14d.sh brings back
L=/SSD/actquant_rloop/E-0191/logs/$1.log; [ -e $L ] && grep -q OutOfMemory $L && mv $L $L.oom; [ -e $L ] && { echo "$L is on file: not run"; exit 1; }; python3 -u $(dirname $0)/hy436b.py replay $1 > $L 2>&1; tail -n 20 $L | cut -c1-900; grep -q "hy436\] DONE" $L
