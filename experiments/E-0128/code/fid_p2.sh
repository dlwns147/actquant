#!/bin/bash
# E-0128 p2 fidelity runs (cwd gs15 E-0128). usage: fid_p2.sh <C> ; 120 traces, all plans in plans_p2 (+ plans2 p_z), per-trace last512 in fid<C>/<id>.json
C=$1
COM="--traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --keep"
if [ "$C" = "64" ]; then python -u code/fast128.py $COM --plans plans2/p_z.json --kv orig --state off --out floor_orig; echo rcfloor $?; fi
python -u code/fast128.py $COM --inbox plans_p2 --kv q --state seg --C $C --out fid$C; echo rcfid $?
