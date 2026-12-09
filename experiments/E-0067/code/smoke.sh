#!/bin/bash
# E-0067 smoke: 2 GSM8K-TRAIN dev items x 6 arms through the production runner (cap 1024, bs 2) -> results/smoke/raw/.
# usage: smoke.sh <gpu> <gpu> <gpu> <gpu> <gpu>
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0067/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/smoke/raw
G=("$@")
i=0
for arm in fp gga-rtn gga-weyl gga+pw-rtn gga+pw-weyl pace48; do
  g=${G[$((i % ${#G[@]}))]}; i=$((i+1))
  bash $C/job.sh E-0067-smoke-$arm $g "cd \$E67/code && python run_dev.py --arm $arm --model \$M4B --n 2 --bs 2 --max_new_tokens 1024 --out $R/$arm.jsonl"
done
