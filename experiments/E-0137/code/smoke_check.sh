#!/bin/bash
# E-0137 smoke checks after smoke.sh: analyzer on the smoke rows, decision cases, pulls results to results/smoke/.
P=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0137; SSHC="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; X=/SSD/actquant_rloop/E-0132; E=/SSD/actquant_rloop/E-0137; SC="scp -q -o ControlMaster=no -o ControlPath=none -F /login2-data/leesangjun/.ssh/origin.conf"
$SC $P/code/analyze137.py $P/code/decision_cases.py gs02-gs15:$E/code/
$SSHC "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0128/code125/env128a.sh; cd $X; mkdir -p $E/smoke; python $E/code/analyze137.py --items items/e137_smoke2.json --d acc137smoke/pu_D93sm.jsonl --g acc137smoke/pu_G93sm.jsonl --dargs \"K3 DK93 20004192\" --gargs \"K3 JG20 19998304\" --reservation /SSD/actquant_rloop/E-0128/code125/reservation.json --nseeds 1 --out $E/smoke/verdict_record.json --perunit $E/smoke/per_unit.jsonl > $E/smoke/analyze.out; python $E/code/decision_cases.py $E/smoke/cases > $E/smoke/cases.out'"
mkdir -p $P/results/smoke; $SC -r gs02-gs15:$E/smoke/verdict_record.json gs02-gs15:$E/smoke/per_unit.jsonl gs02-gs15:$E/smoke/cases.out gs02-gs15:$E/smoke/cases/decision_cases.json gs02-gs15:$E/ka/verdict_ka.json $P/results/smoke/
$SC gs02-gs15:$X/acc137smoke/pu_D93sm.jsonl gs02-gs15:$X/acc137smoke/pu_G93sm.jsonl $P/results/smoke/
