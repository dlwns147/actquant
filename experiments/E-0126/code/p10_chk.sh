#!/bin/bash
O=$A126/p10; TR=$A126/p3/tr/traces118p6.json; IT=/SSD/actquant_rloop/E-0118/items/pilot118.json
E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:auto_max E93_MF=128 E126_LS=400 python -u $E126C/acc126.py K3S20 $O/vref/T_K3LS400_m128.pt $TR $IT $O/acc/K3LS400_vs_T_b.json 2>&1 | grep -E "ls126|agree" | tail -3 | cut -c1-300
