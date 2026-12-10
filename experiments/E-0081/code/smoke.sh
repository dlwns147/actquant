#!/bin/bash
# smoke.sh: sanity76.py on w4-awqclip (also the full run's sanity file) and the 2 train items through the production runner
# (thinking cap 2048, as E-0076's smoke), on GPUs 4 and 5. Waits for both.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0081 || exit 1
( bash code/step.sh E-0081-smoke2-w4-awqclip 4 "python code/gsm76.py --arm w4-awqclip --runs nothink:greedy:1024,nothink:sample:1024,think:sample:16384 --smoke --max_new_override 2048 --out results/smoke/raw/smoke" ) &
( bash code/step.sh E-0081-sanity 5 "python code/sanity76.py --sets w4-awqclip --out results/sanity.json" ) &
wait
