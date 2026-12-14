#!/bin/bash
# E-0128 p2 dev2: token-level tail (W) on sub8, p_c04 + p_r1; compare against decode-replay ref8 (eval128).
COM="--traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --sub sub8.json --keep --gt 262144"
for W in 0 512 100000; do
  python -u code/fast128.py $COM --plans plans2/p_c04.json,plans2/p_r1.json,plans2/p_c22.json --kv q --state seg --C 64 --W $W --repeat 2 --out dev2/w$W; echo rcW$W $?
done
