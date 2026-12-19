#!/bin/bash
# runrc0.sh GPU : p2 step 1, stage B1 of p1 with RC0=1 (pass 2 reads the stored tile), the 14 (plan, half) jobs split over GPUs 0-4; this script runs the jobs of one GPU one after the other (inside aqrl_main).
X=/SSD/actquant_rloop/E-0163; CAP=/SSD/actquant_rloop/E-0159/cap/cap_a.pt; PL=/SSD/actquant_rloop/E-0159/plans; cd $X
G=$1; i=0
for pl in DB7 HX1017 a b c d G7; do for half in 0-11 12-23; do
  if [ $((i % 5)) = $G ]; then
    lay=$(python3 -c "a,b='$half'.split('-');print(','.join(str(x) for x in range(int(a),int(b)+1)))")
    RID=E-0163-p2R-${pl}-${half}
    RC0=1 EARLY=1 CHAIN=1 A2=1 DEBUGCOL=1 code/job163.sh $RID $G $X/code/env163.sh "python code/st163.py $CAP $PL/plan_$pl.pt results/R_${pl}_${half}.pt $lay 2048 64" || exit 1
    while ! grep -q '^EXIT' $X/logs/$RID.log 2>/dev/null; do sleep 10; done
  fi
  i=$((i+1))
done; done
