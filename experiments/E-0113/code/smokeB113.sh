#!/bin/bash
# E-0113 smoke (b): each b arm (SnapKV-D) + R-KV scorer at b 3, at the byte-audit B_b(b, P), on the 2 MATH TRAIN smoke items (k 0, cap 16,384),
# E113_CHECK=1 (compaction invariants). Plus a stress arm (B_b = 512, cap 4,096: many scoring rounds) for each scorer.
# usage: smokeB113.sh <gpu list for the 5 audit arms> <gpu for the stress arms> <tag>
C=/SSD/actquant_rloop/E-0113/code; I=/SSD/actquant_rloop/E-0113/items/smoke113.json; O=/SSD/actquant_rloop/E-0113/smokeB
G=($1); S=$2; T=$3
A="--items $I --k 0 --max-seqs 8 --util 0.6 --out $O"
i=0
for arm in "2 snap" "3 snap" "4 snap" "16 snap" "3 rkv"; do set -- $arm
  bash $C/job113.sh smokeB_b$1$2_$T ${G[$i]} "E113_CHECK=1 python $C/run113.py --b $1 --scorer $2 --Bb audit --cap 16384 $A"; i=$((i+1))
done
bash $C/job113.sh smokeB_stress_$T $S "E113_CHECK=1 python $C/run113.py --b 3 --scorer snap --Bb 512 --cap 4096 --tag stress $A; E113_CHECK=1 python $C/run113.py --b 3 --scorer rkv --Bb 512 --cap 4096 --tag stress $A"
