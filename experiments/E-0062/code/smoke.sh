#!/bin/bash
# E-0062 smoke: fp16 + knap7, 2 items x 6 tasks, J on 2 gov + 2 wiki windows (path check), through the production driver
# code/score62.py; raw rows in results/smoke/raw; then finalize.py -> results/smoke/{per_unit.jsonl,metrics.json,outputs.jsonl}.
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0062; A=/SSD/actquant_rloop/E-0062; RID=$1
python3 -u $E/code/score62.py --cfgs $E/results/inputs/cfgs.json --only fp16,knap7 --panel_dir $A --m 2 --out $E/results/smoke/raw --run_id $RID \
  --n_gov 2 --n_wiki 2 --jb_gov 2 --jb_wiki 2
python3 $E/code/finalize.py $E/results/smoke/raw $E/results/smoke
