#!/bin/bash
# E-0064 prereg (v) dev re-check: 40 GSM8K-train dev items, 4B, rtn8 (GPU A) and ef8 (GPU B), bs 40, registered
# sampler and scorer; then: python code/dev_check.py.   usage: devcheck.sh <gpuA> <gpuB>
GA=${1:-2}; GB=${2:-5}
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0064/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0064/results/dev_recheck
bash $C/job.sh E-0064-devcheck2-4B-rtn8 $GA "cd $C && python run_eval.py --arm rtn8 --model \$M4B --model_tag 4B --split train --bs 40 --out $R/4B_rtn8.jsonl"
bash $C/job.sh E-0064-devcheck2-4B-ef8 $GB "cd $C && python run_eval.py --arm ef8 --model \$M4B --model_tag 4B --split train --bs 40 --out $R/4B_ef8.jsonl"
