#!/bin/bash
# end403.sh RUN.. (host; step 403): waits for the four runs, then the frozen reading -> read403.txt
cd "$(dirname "$0")"; for r in "$@"; do until grep -qE '^(EXIT|CANCELLED)' ../runs/$r/log.txt; do sleep 15; done; done; sleep 20
for a in Z0s G2s F4s P4s; do tail -n 1 /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/logs/an403_$a.log | grep -q DONE || { echo "$a not finished: nothing read"; exit 1; }; done
python3 read403.py 2>&1 | tee ../read403.txt; date
