#!/bin/bash
# finalize.sh: raw outputs of the full run (results/full/<run_id>/) -> results/{per_unit.jsonl, outputs.jsonl,
# metrics.json, acceptance.json, breakdown.md}; finalize.py writes results/finalize.done (run ids) only when every
# expected configuration id (8 Qwen3 + 12 Llama, cfgs.json) has every expected item id (gov 16, wiki 32, json 200,
# niah 100) in both modes.
set -eu
cd /SSD/actquant_rloop/work/rloop/experiments/E-0051
python3 code/finalize.py --raw results/full --out results --cfgs_json results/inputs/cfgs.json \
  --expect 'qwen3=all;llama=all' --n_items gov=16,wiki=32,json=200,niah=100
if [ -f results/finalize.done ]; then cat results/finalize.done; else echo 'finalize.done not written: incomplete'; exit 4; fi
