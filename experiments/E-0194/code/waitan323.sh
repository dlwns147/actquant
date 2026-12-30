#!/bin/bash
# waitan323.sh: waits for r4262 to r4267, r4269 (step 323 L), then readan323.py
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194
for r in 4262 4263 4264 4265 4266 4267 4269; do until grep -q ^EXIT runs/r$r/log.txt; do sleep 15; done; echo "r$r $(grep ^EXIT runs/r$r/log.txt | tail -1)"; done
cd code && python3 readan323.py 2>&1 | tee readan323.txt; date
