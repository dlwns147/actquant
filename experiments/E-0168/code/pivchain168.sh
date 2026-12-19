#!/bin/bash
X=/SSD/actquant_rloop/E-0168; PL=/SSD/actquant_rloop/E-0159/plans; CAP=/SSD/actquant_rloop/E-0159/cap/cap_a.pt; cd $X
for half in 0-11 12-23; do
  lay=$(python3 -c "a,b='$half'.split('-');print(','.join(str(x) for x in range(int(a),int(b)+1)))")
  CLASSIFY=0 E168_QUOT=1 RC0=1 EARLY=1 CHAIN=1 code/job168.sh E-0168-p2P2-G7-${half} 0 $X/code/env168.sh "python code/st168c.py $CAP $PL/plan_G7.pt results/P2_G7_${half}.pt $lay 2048 64" || exit 1
  while ! grep -q '^EXIT' logs/E-0168-p2P2-G7-${half}.log 2>/dev/null; do sleep 10; done
done
