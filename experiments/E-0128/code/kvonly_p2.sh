#!/bin/bash
# E-0128 p2: KV-only fast128 (state plan ignored = fp32) on N strat traces for all plans. usage: kvonly_p2.sh <N> <out>
N=$1; OUT=$2
python -u code/fast128.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --sub sub$N.json --gt 140000 --inbox plans_p2 --kv q --state off --util 0.6 --out $OUT; echo rckv $?
