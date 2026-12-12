#!/bin/bash
# exec_14 memory check: slice memory g128 / g32 (U4, U2), then a production-like run100j R (U4) on 130 short200 items at cap 128 (B by formula, 2 slices).
C=${E98C:-$E98/code}; rc=0
for c in U4 U2; do E98_KVG=128 python -u $C/mem14.py $c || rc=1; E98_KVG=32 python -u $C/mem14.py $c || rc=1; done
E98_KVG=128 E98I_ANYCAP=1 python -u $C/run100j.py --row R --name R_mem14 --out /SSD/actquant_rloop/E-0098/x14/mem14 --sel smoke --nitems 130 --cap 128 --items /SSD/actquant_rloop/E-0100/short200.json || rc=1
exit $rc
