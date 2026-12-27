#!/bin/bash
# gr166.sh split|end|grade aSG|bSG|cSG [mk166.py | mk166u.py]: baseline arms of step 166 on gs14 (container aqrl_e187, CPU); specs and results come back. Prints no score
F=/login2-data/leesangjun/.ssh/origin.conf; W=$1 a=$2 P=${3:-mk166.py}
case $W in split) X="python3 -u $P split q66${a}0 && python3 -u $P split q66${a}1";; end|grade) X="python3 -u $P $W $a";; *) exit 2;; esac
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/SSD/actquant_rloop/E-0054/hybridquant/src E170_DM=1; { $X; } 2>&1 | tail -14; exit \${PIPESTATUS[0]}'"; r=$?
ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets && tar cf - \$(ls E-0191/specs/*35_*66$a.json E-0194/b/results/*d66$a*.jsonl 2>/dev/null)" 2>/dev/null | tar xf - -C /data-store1/leesangjun/SSD/SJ/actquant_rloop 2>/dev/null
exit $r
