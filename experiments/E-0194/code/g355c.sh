#!/bin/bash
# g355c.sh TAG (step 355, control of the gate): the static arm with the prompt's STATE rounded every 128 tokens as before 12-31 (KX355=state): gate355.py must say FAIL at S. Then the gate on the static arm under the new rule
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; T=/dev/shm/aqrl_tmp/gate355_$1; L=$A/E-0191/logs/$1.log; mkdir -p $T; exec > >(tee $L) 2>&1
for x in state new; do j=q179zg60G$x; mkdir -p $T/$j; KX355=$x GATE355=$T/$j RF_SLOTS=3 bash $C/k355.sh $j 2>&1 | grep "k355\]\|FAIL\|complete" | cut -c1-300; echo "== gate $x"; python3 $C/gate355.py $T/$j 2>&1 | grep "PASS\|FAIL\|tokens" | cut -c1-330 | tee $T/$x.txt; done
r=1; grep -q "^  S:.*FAIL" $T/state.txt && grep -q "gate355\] PASS" $T/new.txt && r=0; rm -rf $T; [ $r = 0 ] && echo "g355c PASS (old rule caught, new rule passes)" || echo "g355c FAIL"; exit $r
