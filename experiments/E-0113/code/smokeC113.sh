#!/bin/bash
# E-0113 exec_2 smoke: b8 snap audit, b8 rkv audit, b8 evict-nothing reference on the 2 smoke113 MATH TRAIN items (k 0, cap 16,384, E113_CHECK=1).
# usage: smokeC113.sh <gpu_snap> <gpu_rkv> <gpu_ref> <tag>
C=/SSD/actquant_rloop/E-0113/code; I=/SSD/actquant_rloop/E-0113/items/smoke113.json; O=/SSD/actquant_rloop/E-0113/smokeB
A="--items $I --k 0 --max-seqs 8 --util 0.6 --out $O"
bash $C/job113.sh smokeC_b8snap_$4 $1 "E113_CHECK=1 python $C/run113.py --b 8 --scorer snap --Bb audit --cap 16384 $A"
bash $C/job113.sh smokeC_b8rkv_$4 $2 "E113_CHECK=1 python $C/run113.py --b 8 --scorer rkv --Bb audit --cap 16384 $A"
bash $C/job113.sh smokeC_b8ref_$4 $3 "python $C/run113.py --b 8 --Bb inf --cap 16384 $A"
