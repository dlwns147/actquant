#!/bin/bash
# Idempotent: analysis on whatever tf73 outputs exist; results/finalize.done only when every registered file exists.
E=/SSD/actquant_rloop/work/rloop/experiments/E-0073
source $E/code/env.sh
cd $E
python3 code/analysis73.py --arms_dirs results/tf_arms_g4,results/tf_arms_g5 --comp_dir results/tf_comp \
  --out results/metrics.json --per_unit results/per_unit.jsonl --outputs results/outputs.jsonl > results/analysis.log 2>&1 || exit 1
python3 code/conditions73.py results >> results/analysis.log 2>&1
n4=$(ls results/tf_arms_g4/*.b[0-5].npz 2>/dev/null | wc -l); n5=$(ls results/tf_arms_g5/*.b[0-5].npz 2>/dev/null | wc -l)
nc=$(ls results/tf_comp/*.b[0-2].npz 2>/dev/null | wc -l)
echo "files: arms_g4 $n4/30 arms_g5 $n5/24 comp $nc/162" >> results/analysis.log
if [ "$n4" = 30 ] && [ "$n5" = 24 ] && [ "$nc" = 162 ]; then
  echo "run ids: E-0073-arms-g4 E-0073-comp-arms-g5 ($(date -Is))" > results/finalize.done
fi
