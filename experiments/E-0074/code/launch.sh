#!/bin/bash
# E-0074 dev run: 3 detached chains (one job each, rules 4-6) on gs15 GPUs 1 6 7 (the PI's assignment).
# 100 MATH TRAIN dev ids x cap 8192 x bs 100 (one lockstep batch). greedy: bf16, U, F, S, gpw (all 5 arms);
# sample (E-0064 sampler): F, S, gpw only (GPU-h cap 8: bf16 / U sampled are not run; see report Deviations).
# Greedy arms first in every chain, so a stop at the cap loses only sampled arms.
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0074/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0074/results/raw
r() { echo "python run_dev.py --arm $1 --decode $2 --bs 100 --max_new_tokens 8192 --out $R/$2/$1.jsonl"; }
bash $C/job.sh E-0074-chain-g1 1 "cd \$E74/code && $(r gpw greedy) && $(r gpw sample)"
bash $C/job.sh E-0074-chain-g6 6 "cd \$E74/code && $(r F greedy) && $(r S greedy) && $(r F sample)"
bash $C/job.sh E-0074-chain-g7 7 "cd \$E74/code && $(r bf16 greedy) && $(r U greedy) && $(r S sample)"
