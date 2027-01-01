#!/bin/bash
# end409.sh CELL FIRST.. (host; step 409): waits for the runs, places the known refusals (method rows), grades KOR in the box, frozen reading -> read409_CELL.txt
cd "$(dirname "$0")"; c=$1; shift; B=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b
for r in "$@"; do until grep -qE '^(EXIT|CANCELLED)' ../runs/r$r/log.txt; do sleep 20; done; done; sleep 10
[ $c = w4 ] || bash place409.sh $(cd /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs; ls q179$c[468]O*.json | sed 's/.json//') 2>&1 | grep -v "on file"
python3 read409.py rows $c && bash box306.sh $B/kor409_$c.rows.jsonl $B/kor409_$c.score.json | tail -n 2 | cut -c1-300; python3 read409.py read 2>&1 | tee ../read409_$c.txt; date
