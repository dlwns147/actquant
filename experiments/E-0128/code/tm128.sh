#!/bin/bash
# E-0128 p1 timing / machinery job (inside aqrl_main via job128.sh, cwd /SSD/actquant_rloop/E-0128): 3 plans in ONE loaded model (all-4bit KV + fp32 state; random plan; 2-bit KV + 8-bit state), protocol full | sub40.
# usage: tm128.sh full|sub
MODE=$1; mkdir -p tm
python3 code/mkplans128.py tm/in_$MODE results/calib128.npz code/reservation.json devA=z devB=r1 devC=c2_2 || exit 1
SUB=""; [ "$MODE" = "sub" ] && SUB="--sub sub40.json"
python -u code/eval128.py --traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --inbox tm/in_$MODE --out tm/$MODE --idle-exit 5 --util 0.75 --keep64 --max-plans 3 --tag tm$MODE $SUB
