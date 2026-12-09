#!/bin/bash
# E-0074 smoke: 2 MATH-TRAIN dev items x 5 arms (greedy) + F (sample), cap 1024, bs 2, through the production runner,
# one detached job per GPU (arms chained inside it) -> results/smoke/raw/<decode>/<arm>.jsonl
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0074/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0074/results/smoke/raw
r() { echo "python run_dev.py --arm $1 --decode $2 --n 2 --bs 2 --max_new_tokens 1024 --out $R/$2/$1.jsonl"; }
bash $C/job.sh E-0074-smoke-g$1 $1 "cd \$E74/code && $(r bf16 greedy) && $(r gpw greedy)"
bash $C/job.sh E-0074-smoke-g$2 $2 "cd \$E74/code && $(r F greedy) && $(r S greedy)"
bash $C/job.sh E-0074-smoke-g$3 $3 "cd \$E74/code && $(r U greedy) && $(r F sample)"
