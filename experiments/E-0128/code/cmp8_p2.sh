#!/bin/bash
# E-0128 p2: fast128 variants on sub8 for the plans_rand set (like-for-like fidelity vs eval128 decode replay ref8). cwd gs15 E-0128. NW=4.
export E125_NW=4
COM="--traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --sub sub8.json --gt 140000 --inbox plans_rand --kv q --util 0.6"
python -u code/fast128.py $COM --state seg --C 64 --W 100000 --out c8_tok; echo rc_tok $?
python -u code/fast128.py $COM --state seg --C 64 --W 0 --out c8_seg64; echo rc_seg64 $?
python -u code/fast128.py $COM --state seg --C 64 --W 1024 --out c8_hyb1024; echo rc_hyb $?
python -u code/fast128.py $COM --state off --out c8_kv; echo rc_kv $?
