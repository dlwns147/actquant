#!/bin/bash
# finalize.sh: raw outputs of the full run (results/full/<run_id>/) -> results/{per_unit.jsonl, outputs.jsonl,
# metrics.json, acceptance.json, breakdown.md}; finalize.py writes results/finalize.done (run ids) only when all
# 20 configurations (8 Qwen3 + 12 Llama) are present.
set -eu
cd /SSD/actquant_rloop/work/rloop/experiments/E-0051
python3 code/finalize.py --raw results/full --out results --expect_cfgs 20
test -f results/finalize.done && cat results/finalize.done
