#!/bin/bash
# E-0069: raw outputs -> results/{per_unit.jsonl, metrics.json, outputs.jsonl, curve.csv}; marks finalize.done.
set -e
cd /SSD/actquant_rloop/work/rloop/experiments/E-0069
source code/env.sh
test -f results/raw/run.json
python code/analyze.py results/raw results
python -c "import json;assert json.load(open('results/metrics.json'))['n_docs']==64"
echo "E-0069-full" > results/finalize.done
