#!/bin/bash
# waitan322.sh: reads the answers of mk322n.py when all six runs have ended
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194; for r in 4215 4216 4221 4222 4223 4233; do until grep -q ^EXIT runs/r$r/log.txt; do sleep 15; done; echo "r$r $(tail -n 1 runs/r$r/log.txt)"; done; cd code; python3 readan322.py | tee readan322.txt; date
