#!/bin/bash
# end420.sh (host; step 420): after r5372 .. r5380: brings back and links the pool runs' rows, grades 16K (ga414.sh) and KOR (box306.sh), prints peaks, frozen reading -> ../read420.txt
cd "$(dirname "$0")"; F=/login2-data/leesangjun/.ssh/origin.conf; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; B=$D/E-0194/b
for r in $(seq 5372 5380); do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 30; done; done; sleep 10
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'O=/SSD/actquant_rloop/E-0194/b; for k in 0 1; do for f in \$O/q179v50O2\${k}_413s.jsonl*; do [ -e \${f/_413s/} ] || ln \$f \${f/_413s/}; done; done'" 2>/dev/null
ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets && tar cf - \$(ls E-0194/b/q179kp[468]O2_413s.jsonl E-0194/b/q179v50O2[01]_413s.jsonl)" 2>/dev/null | tar xf - -C $D --skip-old-files
for v in end grade; do bash ga414.sh $v 50 v O2 2>&1 | tail -n 4; done
[ -s $B/results/side_q179v50O2.json ] || ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets && tar cf - E-0194/b/results/side_q179v50O2.json" 2>/dev/null | tar xf - -C $D --skip-old-files
python3 read420.py rows && bash box306.sh $B/kor420.rows.jsonl $B/kor420.score.json | tail -n 2 | cut -c1-300
{ for r in $(seq 5372 5380); do grep -aE '^\[state413\] ledger|^EXIT|FAIL|cmp276\] [0-9]' ../runs/r$r/log.txt | sed "s/^/r$r /" | cut -c1-260; done; python3 read420.py read; } 2>&1 | tee ../read420.txt; date
