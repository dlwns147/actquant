#!/bin/bash
# launch189.sh CHUNK...: one lab.py run per item chunk (00..07); each job runs all six arms on that chunk, so arm is not confounded with node.
cd /login2-data/leesangjun/SJ/actquant/rloop
for c in "$@"; do python3 scripts/lab.py run E-0189 --gpus 1 --hours 1.6 --note "main: item chunk $c, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)" -- bash experiments/E-0189/code/sjobcmd189.sh main_$c "bash code/run189.sh n-G7_$c n-G7M3_$c n-F3_$c n-DPM4_$c n-DB7_$c q-G7M3_$c"; done
