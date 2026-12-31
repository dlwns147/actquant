#!/bin/bash
# t368.sh SPEC (container, through gs14c.sh GPU t368.sh q368n0 q368n1 q368h0 q368h1 q368m q368k): parity and smoke of step 368, 8 slots. x0 = the present form (k361.sh), x1 = the new form with 2 bit everywhere and equal arenas (k368.sh), then tokens, step records, bytes, widths must be the same; q368m, q368k: mixed final widths, every check of the driver on
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; export RF_SLOTS=8; j=$1
case $j in q368[nh]0) exec bash $C/k361.sh $j;; q368[nh]1) bash $C/k368.sh $j && python3 $C/ledger368.py same $O/${j%1}0.jsonl $O/$j.jsonl && echo "$j PARITY PASS";; q368[mk]) K368_CHK=1 bash $C/k368.sh $j && grep -q "ALL CHECKS PASS" /SSD/actquant_rloop/E-0191/logs/${j}_pk.log && echo "$j SMOKE PASS";; *) exit 2;; esac
