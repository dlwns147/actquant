#!/bin/bash
# waitB322.sh: reads i20 (B), (C) when r4235, r4236, r4239 to r4250 have ended
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194; for r in 4235 4236 4239 4240 4241 $(seq 4247 4250) $(seq 4254 4258); do until grep -q ^EXIT runs/r$r/log.txt; do sleep 15; done; echo "r$r $(tail -n 1 runs/r$r/log.txt)"; done; cd code; python3 readB322.py | tee readB322.txt | cut -c1-900; date
