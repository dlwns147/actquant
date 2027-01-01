#!/bin/bash
# end426b.sh (host; step 426) = end426.sh + the known false alarm of k371 / k399 (prompts came from the cache, so 'the exact prompt rule was not at work'): an output whose ONLY failure is that line and whose verify line says PASS gets its plain name; read426.py then holds every replayed token against the original run
cd "$(dirname "$0")"; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; F=/login2-data/leesangjun/.ssh/origin.conf; A=/SSD/actquant_rloop; R=/SSD/actquant_rloop/e185/assets
for r in $(seq 5392 5399); do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 15; done; done; sleep 20
for r in $(seq 5392 5399); do L=../runs/r$r/log.txt; grep -q ' FAIL: ' $L || continue; n=$(grep -oE '^q179u50O[a-z][01]f FAIL' $L | head -1 | cut -d' ' -f1)
 [ "$(grep ' FAIL: ' $L | grep -vc 'the exact prompt rule was not at work')" = 0 ] && grep -q "^\[verify[0-9]*\] $n:.*PASS" $L || { echo "$n: another failure, not linked"; continue; }
 ssh -n -F $F gs02-gs14 "cd $R/E-0194/b && for f in ${n}_pk.jsonl*; do ln \$f \${f/_pk.jsonl/.jsonl}; done; cd $R && tar cf - E-0194/b/$n.jsonl*" 2>/dev/null | tar xf - -C $D --skip-old-files; echo "$n linked"; done
for a in Og Op Of Oz; do for s in 0 1; do [ -s $D/E-0194/b/q179u50$a${s}f.jsonl ] || { echo "$a$s missing: nothing read"; exit 1; }; done; done
python3 read426.py score || { echo 'score failed'; exit 1; }
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'cd $A/work/rloop/experiments/E-0194/code && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$A/E-0054/hybridquant/src E170_DM=1; python3 -u grade426.py 2>&1 | tail -5'" 2>&1 | grep -v mux
ssh -n -F $F gs02-gs14 "cd $R/E-0194/b/results && tar cf - score_426.json" 2>/dev/null | tar xf - -C $D/E-0194/b --skip-old-files
python3 read426.py right; date
