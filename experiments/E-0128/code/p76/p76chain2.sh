#!/bin/bash
# E-0128 p76 chain 2 (PREPARED, not started; run from the login node after the stage-A/B cells are done): pull cells -> costs76.npz -> DP plans -> push -> held-out accuracy jobs.
# usage: bash code/p76/p76chain2.sh <fill|nofill>    (fill = interpolate unmeasured widths, label the plan 'filled'; see mkp76dp.py)
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128 || exit 1
S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; R=/SSD/actquant_rloop/E-0128; export OMP_NUM_THREADS=8
mkdir -p results/p76/cells results/p76/dp
for d in $($S "docker exec aqrl_main bash -c 'ls -d $R/p76/cells_c24_w*'" ); do b=$(basename $d); mkdir -p results/p76/cells/$b; $S "docker exec aqrl_main tar -C $d -cf - ." | tar -C results/p76/cells/$b -xf -; done
D=$(ls -d results/p76/cells/cells_c24_w*); python3 code/p76/ana_p76.py costs results/p76/costs76.npz $D > results/p76/ana_costs.log 2>&1 || exit 3
F=""; [ "$1" = fill ] && F=--fill
python3 code/p76/mkp76dp.py results/p76/costs76.npz results/p76/dp $F --tag P76 > results/p76/dp.log 2>&1 || exit 4
tar -cf - -C results/p76/dp bits_P76_7.npy bits_P76_9p09.npy | ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec -i aqrl_main bash -c 'mkdir -p $R/p76/conv && tar -C $R/p76/conv -xf -'"
$S "docker exec aqrl_main bash -c 'cd $R; python3 p12/conv_p12.py p76/conv | tail -3'"
B() { python3 -c "import json;print(json.load(open('results/p76/dp/check_P76.json'))['$1']['bytes'])"; }
P=$R/p76/conv
$S "docker exec aqrl_main bash -c 'cd $R; cat >> p52/accjobs.txt <<EOT
M76DB7|J|K3 DB7 $R/p52/conv/plan_DB7.pt 6998368 -|6,7,8,9
M76H7|J|K3 H7 $R/p69/conv/plan_H7.pt 6998368 -|6,7,8,9
M76HG7|J|K3 HG7 $R/p69/conv/plan_HG7.pt 6998368 -|6,7,8,9
M76P7|J|K3 P76_7 $P/plan_P76_7.pt $(B P76_7) -|6,7,8,9
M76DB7s10|J|K3 DB7 $R/p52/conv/plan_DB7.pt 6998368 -|10,11,12,13
M76H7s10|J|K3 H7 $R/p69/conv/plan_H7.pt 6998368 -|10,11,12,13
M76HG7s10|J|K3 HG7 $R/p69/conv/plan_HG7.pt 6998368 -|10,11,12,13
M76P7s10|J|K3 P76_7 $P/plan_P76_7.pt $(B P76_7) -|10,11,12,13
M76DB9|J|K3 DB9p09 $R/p52/conv/plan_DB9p09.pt 9088096 -|6,7,8,9
M76H9|J|K3 H9p09 $R/p69/conv/plan_H9p09.pt 9088096 -|6,7,8,9
M76P9|J|K3 P76_9p09 $P/plan_P76_9p09.pt $(B P76_9p09) -|6,7,8,9
EOT
tail -4 p52/accjobs.txt'"
# lanes: the p60wait.sh pattern (waits for a free GPU in {0,1,2,4,5,7}); items = held-out MATH-500 sample
$S "docker exec aqrl_main bash -c 'cd $R; ITEMS=mathheld76.json setsid nohup bash code/p60wait.sh M76P7 M76DB7 M76H7 M76HG7 M76P7s10 M76DB7s10 M76H7s10 M76HG7s10 M76P9 M76DB9 M76H9 > logs/p76_accwait.log 2>&1 < /dev/null & echo launched'"
