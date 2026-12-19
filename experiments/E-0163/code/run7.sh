#!/bin/bash
# run7.sh WAVE: stage B part 1, queued on GPUs (inside aqrl_main). wave 1 = DB7 HX1017 a b, wave 2 = c d G7. EARLY=1 CHAIN=1 A2=1
X=/SSD/actquant_rloop/E-0163; CAP=/SSD/actquant_rloop/E-0159/cap/cap_a.pt; PL=/SSD/actquant_rloop/E-0159/plans; cd $X
if [ "$1" = 1 ]; then PLANS="DB7 HX1017 a b"; else PLANS="c d G7"; fi
i=0
for pl in $PLANS; do for half in 0-11 12-23; do
  lay=$(python3 -c "a,b='$half'.split('-');print(','.join(str(x) for x in range(int(a),int(b)+1)))")
  EARLY=1 CHAIN=1 A2=1 DEBUGCOL=1 code/job163.sh E-0163-S-${pl}-${half} $i $X/code/env163.sh "python code/st163.py $CAP $PL/plan_$pl.pt results/S_${pl}_${half}.pt $lay 2048 64"
  i=$((i+1))
done; done
