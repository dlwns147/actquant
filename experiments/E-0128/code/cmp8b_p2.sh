#!/bin/bash
# E-0128 p2: hybrid sweep (chunk-boundary C=64 up to the last W tokens, token level for the last W) on sub8 x plans_rand. NW=4.
export E125_NW=4
COM="--traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --sub sub8.json --gt 140000 --inbox plans_rand --kv q --util 0.6 --state seg --C 64"
for W in 256 2048 4096 8192; do python -u code/fast128.py $COM --W $W --out c8_hyb$W; echo rc_hyb$W $?; done
