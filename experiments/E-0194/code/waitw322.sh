#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194; until grep -q ^EXIT runs/r4252/log.txt; do sleep 15; done; tail -n 3 runs/r4252/log.txt | cut -c1-300; cd code; python3 readw322.py | tee readw322.txt | cut -c1-600; date
