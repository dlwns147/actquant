#!/bin/bash
# GPU 1: parity (item 1). GPU 2: kv4 -> kv2 -> wdense. GPU 6: kv16 -> kvprog. A waiting job watches the previous job's EXIT stamp.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0080
w() { echo "while ! grep -q ^EXIT results/logs/E-0080-$1.log; do sleep 15; done;"; }
R=results/raw; mkdir -p $R
M="python code/mem80.py --out $R --batch 1,4,16"
bash code/job.sh E-0080-parity 1 "python code/parity80.py --out $R"
bash code/job.sh E-0080-kv4 2 "$M --kv 4"
bash code/job.sh E-0080-kv16 6 "$M --kv 16"
sleep 2
bash code/job.sh E-0080-kv2 2 "$(w kv4) $M --kv 2"
bash code/job.sh E-0080-kvprog 6 "$(w kv16) $M --kv prog"
bash code/job.sh E-0080-wdense 2 "$(w kv2) $M --kv 16 --ctx 16384 --wdense && $M --kv 4 --ctx 16384 --wdense && $M --kv 2 --ctx 16384 --wdense"
