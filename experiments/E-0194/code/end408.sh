#!/bin/bash
# end408.sh (host; step 408): after r5274 .. r5277 and step 407's grades: grade W4 alone on gs14, read by the frozen rule -> read408.txt
cd "$(dirname "$0")"; F=/login2-data/leesangjun/.ssh/origin.conf; D=/SSD/actquant_rloop; P=/data-store1/leesangjun/SSD/SJ/actquant_rloop
for r in 5274 5275 5276 5277; do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 15; done; done; sleep 10
tar cf - read408.py g407.py | ssh -F $F gs02-gs14 "docker exec -i aqrl_e187 tar xkf - -C $D/work/rloop/experiments/E-0194/code" 2>/dev/null
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd $D/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$D/E-0054/hybridquant/src E170_DM=1; python3 -u read408.py rows 2>&1 | tail -20'"
ssh -n -F $F gs02-gs14 "cd $D/e185/assets && tar cf - E-0194/b/results/side408_r.json E-0194/b/results/side408_u.json E-0194/b/results/side408_v.json" | tar xf - -C $P --skip-old-files
for k in r50Oz u50Oz v50Oz; do until [ -s $P/E-0194/b/results/side_q179$k.json ]; do sleep 15; done; done; sleep 5
python3 read408.py read 2>&1 | tee ../read408.txt; date
