#!/bin/bash
# E-0122 p1 smoke (cwd /SSD/actquant_rloop/E-0122): 8 traces x 1,024 tokens: A0 teacher, A0-as-student, PK@80, S20@80 (s32 fixed path), SPK@80, then chk122 smoke.  Exit 5 on failure.
export E67=/SSD/actquant_rloop/E-0122/p1/e67; D=p1/gs15; mkdir -p $D/cells $D/smoke logs
J="python -u code/jsd122.py --traces p1/traces122.json --items p1/items_sel.json --n 8 --tmax 1024"
S32="env E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=400"
{ $J --arm A0 --teacher --out $D/smoke/T.pt > logs/p1smoke_T.log 2>&1 &&
  $J --arm A0 --teacher-file $D/smoke/T.pt --out $D/smoke/A0.pt > logs/p1smoke_A0.log 2>&1 &&
  $J --arm PK --mb 80 --teacher-file $D/smoke/T.pt --out $D/smoke/PK80.pt > logs/p1smoke_PK80.log 2>&1 &&
  $S32 $J --arm SPK --sched-arm S20 --s32 plans/plan_S20.pt --mb 80 --teacher-file $D/smoke/T.pt --out $D/smoke/S20_80.pt > logs/p1smoke_S20.log 2>&1 &&
  $J --arm SPK --mb 80 --teacher-file $D/smoke/T.pt --out $D/smoke/SPK80.pt > logs/p1smoke_SPK80.log 2>&1 &&
  python code/chk122.py smoke $D/smoke/T.pt $D/smoke/A0.pt $D/smoke/PK80.pt $D/smoke/S20_80.pt $D/smoke/SPK80.pt > logs/p1smoke_chk.log 2>&1; } || { touch $D/SMOKE_FAIL; tail -3 logs/p1smoke_*.log; exit 5; }
cat logs/p1smoke_chk.log
