#!/bin/bash
# E-0128 p2 dev: A0 floor + machinery on 8 traces. cwd = assets E-0128.
COM="--traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --sub sub8.json --keep"
PL=plans2/p_z.json,plans2/p_r1.json,plans2/p_c22.json,plans2/p_c04.json,plans2/p_c20.json
python -u code/fast128.py $COM --plans plans2/p_z.json --kv orig --state off --out dev2/orig_off --tag a; echo rc1 $?
python -u code/fast128.py $COM --plans plans2/p_z.json --kv nq --state off --out dev2/nq_off; echo rc2 $?
python -u code/fast128.py $COM --plans $PL --kv q --state seg --C 64 --repeat 2 --out dev2/q_seg64; echo rc3 $?
