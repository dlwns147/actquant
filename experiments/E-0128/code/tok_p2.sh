#!/bin/bash
# E-0128 p2: token-level (decode semantics) fast128 on N strat traces; usage: tok_p2.sh <N> <out> [plans dir]; timing + fidelity. cwd gs15 E-0128. NW=4.
export E125_NW=4
N=$1; OUT=$2; PD=${3:-plans_p2}
python -u code/fast128.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --sub sub$N.json --gt ${4:-262144} --inbox $PD --kv q --state seg --C 64 --W 100000 --util 0.6 $5 --out $OUT; echo rctok $?
