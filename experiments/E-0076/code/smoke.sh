#!/bin/bash
# smoke.sh: the 2 train items through the production runner for the five primary arms (thinking cap 2048, the cap of E-0068's
# W4 / BF16 smoke rows), plus sanity76.py on the g128 sets; one lane per GPU 0, 4, 5; waits for all lanes.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0076 || exit 1
one() { bash code/step.sh E-0076-smoke2-$2 $1 "python code/gsm76.py --arm $2 --runs nothink:greedy:1024,nothink:sample:1024,think:sample:16384 --smoke --max_new_override 2048 --out results/smoke/raw/gsm"; }
( one 0 w3-awqgptq; one 0 w3-awqclip ) & ( one 4 w3-ar; one 4 w2-awqclip ) &
( one 5 w2-ar; bash code/step.sh E-0076-smoke2-sanity 5 "python code/sanity76.py --sets w3-awqclip,w2-awqclip,w3-ar,w2-ar --out results/smoke/sanity.json" ) &
wait
