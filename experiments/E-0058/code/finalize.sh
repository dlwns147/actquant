#!/bin/bash
# E-0058 finalize: check the full job ended rc 0 and every cell has 200 prompts, then raw rows -> results/per_unit.jsonl,
# outputs.jsonl, registered_verdict.json, summary.{json,md}; on success write results/finalize.done.
set -eu
ROOT=/SSD/actquant_rloop/work/rloop
X=$ROOT/experiments/E-0058
cd $ROOT
grep -q '^EXIT 0 ' $X/results/logs/E-0058-full.log || { echo "E-0058-full did not end with EXIT 0"; exit 1; }
PYTHONDONTWRITEBYTECODE=1 python3 $X/code/aggregate.py $X/results/raw $X/results --expect 200
printf 'run_ids: E-0058-full\nraw: results/raw/rows_L32768.jsonl results/raw/rows_L8192.jsonl\nexchange_sha256: %s\ndate: %s\n' "$(cut -d' ' -f1 $X/results/exchange.sha256)" "$(date -Is)" > $X/results/finalize.done
echo "finalize done"
