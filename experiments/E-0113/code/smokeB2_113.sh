#!/bin/bash
# E-0113 smoke (b) part 2: stress arms after the _regroup fix + the evict-nothing references (b 2 / 3 / 4 / 16 at cap 16,384; b 3 at cap 4,096) for the
# prefix check (an eviction arm must equal its no-eviction reference up to its first scoring step). usage: smokeB2_113.sh "<gpus>" <tag>
C=/SSD/actquant_rloop/E-0113/code; I=/SSD/actquant_rloop/E-0113/items/smoke113.json; O=/SSD/actquant_rloop/E-0113/smokeB
G=($1); T=$2; A="--items $I --k 0 --max-seqs 8 --util 0.6 --out $O"
bash $C/job113.sh smokeB_stress_$T ${G[0]} "E113_CHECK=1 python $C/run113.py --b 3 --scorer snap --Bb 512 --cap 4096 --tag stress $A; E113_CHECK=1 python $C/run113.py --b 3 --scorer rkv --Bb 512 --cap 4096 --tag stress $A; python $C/run113.py --b 3 --Bb inf --cap 4096 --tag ref4k $A"
bash $C/job113.sh smokeB_ref23_$T ${G[1]} "python $C/run113.py --b 3 --Bb inf --cap 16384 $A; python $C/run113.py --b 2 --Bb inf --cap 16384 $A"
bash $C/job113.sh smokeB_ref416_$T ${G[2]} "python $C/run113.py --b 4 --Bb inf --cap 16384 $A; python $C/run113.py --b 16 --Bb inf --cap 16384 $A"
