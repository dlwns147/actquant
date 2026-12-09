#!/bin/bash
# Items 1-4 from results/raw; results/finalize.done only when all 3 arms x 120 problems are complete.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0078; source code/env.sh
python code/analysis78.py --raw results/raw --out results > results/finalize.log 2>&1 && echo "E-0078-full-kv4 E-0078-full-kv2 E-0078-full-prog" > results/finalize.done
