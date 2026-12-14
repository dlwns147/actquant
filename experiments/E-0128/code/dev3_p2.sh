#!/bin/bash
# E-0128 p2 dev3: token-level kernel speed vs num_warps (E125_NW) on sub8, W = all.  usage: dev3_p2.sh <NW>
export E125_NW=$1 E128_DBG=${2:-0}
python -u code/fast128.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --sub sub8.json --gt 262144 --plans plans2/p_c04.json --kv q --state seg --C 64 --W 100000 --repeat 2 --out dev3/nw$1d${2:-0}; echo rcNW$1 $?
