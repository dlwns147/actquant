#!/bin/bash
# E-0100 exec_4 acceptance of the six arms on engine98g (one arm per job). usage: accept100.sh <arm>   (R K K2 S S5; Sb is the E-0098 x11 chain's)
# batch (test100g: B1, Bmax, moved rows, short Tmax, graph vs eager; 8 items x 1,024) + known (stored == oracle, 2 items x 700):
#   R K K2: KV oracle (test100f known); S S5: state oracle (test100g known; KV oracle of U4 = R's).
A=$1; O=/SSD/actquant_rloop/E-0100/acc; C=/SSD/actquant_rloop/work/rloop/experiments/E-0100/code; rc=0
echo "PART batch $A $(date +%s)"; python -u $C/test100g.py batch $A $O 1024 || rc=1
echo "PART known $A $(date +%s)"
case $A in R|K|K2) python -u $C/test100f.py known $A $O 700 || rc=1;; *) python -u $C/test100g.py known $A $O 700 || rc=1;; esac
echo "PART_END $A $(date +%s) rc $rc"; exit $rc
