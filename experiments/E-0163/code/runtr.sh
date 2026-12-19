#!/bin/bash
# runtr.sh : p2 step 2 transition: st163 (RC0=1) on the chunk-path prompt-end state of DB7, d, G7: decode from step 0 with the empty queue (fill 0 -> 8, rollover), resync at t=0..11,15-17,24,32,.. every 8 to 71 + chain over 72 steps.
X=/SSD/actquant_rloop/E-0163; PL=/SSD/actquant_rloop/E-0159/plans; cd $X
i=0
for pl in DB7 d G7; do for half in 0-11 12-23; do
  lay=$(python3 -c "a,b='$half'.split('-');print(','.join(str(x) for x in range(int(a),int(b)+1)))")
  G=$((i % 5)); i=$((i+1))
  RC0=1 EARLY=1 CHAIN=1 A2=1 DEBUGCOL=1 code/job163.sh E-0163-p2T-${pl}-${half} $G $X/code/env163.sh "python code/st163.py results/chunk_${pl}_S0.pt $PL/plan_$pl.pt results/T_${pl}_${half}.pt $lay 72 8" || echo "fail $pl $half (GPU $G busy)"
done; done
