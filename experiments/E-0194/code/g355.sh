#!/bin/bash
# g355.sh (container, through gs14c.sh GPU g355.sh TAG; step 355): THE GATE. Three prompts each of a static arm, the present method and PM-KVQ on GGA+PW 5 bit: run with the prompt rule of kivi355.py, then gate355.py against the model's own code and the user's quantizer; then the static arm under the OLD rule as control: the state must NOT pass there
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; T=/dev/shm/aqrl_tmp/gate355_$1; L=$A/E-0191/logs/$1.log; mkdir -p $T; exec > >(tee $L) 2>&1; bad=0
for j in q179xg60G q179xgk1G q179xgk1H; do mkdir -p $T/$j; GATE355=$T/$j RF_SLOTS=3 bash $C/k355.sh $j 2>&1 | tail -n 25 | cut -c1-400; [ ${PIPESTATUS[0]} = 0 ] || { echo "$j run FAIL"; bad=1; }; echo "== gate $j"; python3 $C/gate355.py $T/$j 2>&1 | grep -v "it/s\|falling back" | tail -n 40 | cut -c1-300 | tee $T/$j.txt; grep -q "gate355\] PASS" $T/$j.txt || bad=1; done
rm -rf $T; [ $bad = 0 ] && echo "g355 PASS" || echo "g355 FAIL"; exit $bad
