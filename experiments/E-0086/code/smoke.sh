#!/bin/bash
# smoke.sh: sanity76.py on both builds (GPU 0) and the 2 train items through the production runner (think cap 2048) per arm (GPU 2).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0086 || exit 1
( bash code/step.sh E-0086-sanity 0 "python code/sanity76.py --sets w4-awqonly,w4-awqclipstd --out results/sanity.json" ) &
( for A in w4-awqonly w4-awqclipstd; do bash code/step.sh E-0086-smoke2-$A 2 "python code/gsm76.py --arm $A --runs nothink:greedy:1024,nothink:sample:1024,think:sample:16384 --smoke --max_new_override 2048 --out results/smoke/raw/$A"; done ) &
wait
