#!/bin/bash
# end426.sh (host; step 426): waits for r5392 .. r5399; label-free score first (score426.json), only then the grades and the diagnostic -> read426.txt
cd "$(dirname "$0")"; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; F=/login2-data/leesangjun/.ssh/origin.conf; A=/SSD/actquant_rloop
for r in $(seq 5392 5399); do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 15; done; done; sleep 10
for a in Og Op Of Oz; do for s in 0 1; do [ -s $D/E-0194/b/q179u50$a${s}f.jsonl ] || { echo "$a$s missing: nothing read"; exit 1; }; done; done
python3 read426.py score || { echo 'score failed'; exit 1; }
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd $A/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$A/E-0054/hybridquant/src E170_DM=1; python3 -u grade426.py 2>&1 | tail -5'" 2>&1 | grep -v mux
ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets/E-0194/b/results && tar cf - score_426.json" 2>/dev/null | tar xf - -C $D/E-0194/b --skip-old-files
python3 read426.py right; date
