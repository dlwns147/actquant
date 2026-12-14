#!/bin/bash
# E-0128 p2: chunk-boundary (C) fast128 on all 120 traces for all plans; usage: seg_p2.sh <C> ; plus A0 floor (orig) once.
C=$1; COM="--traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt"
[ "$C" = "64" ] && { python -u code/fast128.py $COM --plans plans2/p_z.json --kv orig --state off --out floor_orig; echo rcfloor $?; }
python -u code/fast128.py $COM --inbox plans_p2 --kv q --state seg --C $C --out seg$C; echo rcseg $?
