#!/bin/bash
# end402.sh RUN.. (host; step 402): waits for the four runs, then the frozen reading -> read402.txt
cd "$(dirname "$0")"; for r in "$@"; do until grep -qE '^(EXIT|CANCELLED)' ../runs/$r/log.txt; do sleep 15; done; done; sleep 20
for a in CC XC CX XX; do tail -n 1 /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/logs/an402_$a.log | grep -q DONE || { echo "$a not finished: nothing read"; exit 1; }; done
python3 read402.py 2>&1 | tee ../read402.txt; date
