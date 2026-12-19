#!/bin/bash
# chain168.sh GPU PLAN HALF : wait for the p2R job of this (plan, half), then p2Tb (transition) and p2Rb (cap_a chain) with st168b.py on GPU (inside aqrl_main)
X=/SSD/actquant_rloop/E-0168; PL=/SSD/actquant_rloop/E-0159/plans; CAP=/SSD/actquant_rloop/E-0159/cap/cap_a.pt; cd $X
G=$1; pl=$2; half=$3
lay=$(python3 -c "a,b='$half'.split('-');print(','.join(str(x) for x in range(int(a),int(b)+1)))")
while ! grep -q '^EXIT' logs/E-0168-p2R-${pl}-${half}.log 2>/dev/null; do sleep 10; done
E168_QUOT=1 RC0=1 EARLY=1 CHAIN=1 A2=1 DEBUGCOL=1 code/job168.sh E-0168-p2Tb-${pl}-${half} $G $X/code/env168.sh "python code/st168b.py $X/../E-0163/results/chunk_${pl}_S0.pt $PL/plan_$pl.pt results/Tb_${pl}_${half}.pt $lay 72 8" || exit 1
while ! grep -q '^EXIT' logs/E-0168-p2Tb-${pl}-${half}.log 2>/dev/null; do sleep 10; done
E168_QUOT=1 RC0=1 EARLY=1 CHAIN=1 A2=1 DEBUGCOL=1 code/job168.sh E-0168-p2Rb-${pl}-${half} $G $X/code/env168.sh "python code/st168b.py $CAP $PL/plan_$pl.pt results/Rb_${pl}_${half}.pt $lay 2048 64"
