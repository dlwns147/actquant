#!/bin/bash
# E-0113 smoke (a): evict-nothing KV3 arm vs the plain vllm111 K arm vs E-0111 test/K rows (same 2 items, cap 1024, max-seqs 8, util .5)
C=/SSD/actquant_rloop/E-0113/code; I=/SSD/actquant_rloop/E-0100/short200.json; O=/SSD/actquant_rloop/E-0113/smokeA
A="--items $I --ids 'math|2690,math|3495' --cap 1024 --max-seqs 8 --util 0.5 --out $O"
bash $C/job113.sh smokeA_ev3inf_r4 0 "python $C/run113.py --b 3 --Bb inf $A"
bash $C/job113.sh smokeA_plainK_r4 1 "python $C/run113.py --plain --b 3 $A"
