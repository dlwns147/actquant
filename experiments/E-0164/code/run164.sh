#!/bin/bash
# run164.sh GPU PLAN... : same-input check (E-0163 st163.py, RC0=1) of the plans given, both layer halves, one after the other on GPU (inside aqrl_main).
X=/SSD/actquant_rloop/E-0164; CAP=/SSD/actquant_rloop/E-0159/cap/cap_a.pt; cd $X
G=$1; shift
for pl in "$@"; do for half in 0-11 12-23; do
  lay=$(python3 -c "a,b='$half'.split('-');print(','.join(str(x) for x in range(int(a),int(b)+1)))")
  RID=E-0164-A-${pl}-${half}
  RC0=1 EARLY=1 CHAIN=1 A2=1 DEBUGCOL=1 code/job164.sh $RID $G $X/code/env164.sh "python code/st163.py $CAP $X/plans/plan_$pl.pt results/A_${pl}_${half}.pt $lay ${T:-2048} 64" || exit 1
  while ! grep -q '^EXIT' $X/logs/$RID.log 2>/dev/null; do sleep 10; done
done; done
