#!/bin/bash
# E-0057 finalize: check both full jobs ended rc 0 and every cell has 200 prompts, then raw rows -> results/
# per_unit.jsonl, outputs.jsonl, registered_verdict.json, summary.{json,md}; on success write results/finalize.done.
set -eu
ROOT=/SSD/actquant_rloop/work/rloop
X=$ROOT/experiments/E-0057
cd $ROOT
for r in E-0057-full-8k E-0057-full-32k; do
  grep -q '^EXIT 0 ' $X/results/logs/$r.log || { echo "$r did not end with EXIT 0"; exit 1; }
done
python3 $X/code/aggregate.py $X/results/raw $X/results --expect 200
printf 'run_ids: E-0057-full-8k E-0057-full-32k\nraw: results/raw/rows_L8192.jsonl results/raw/rows_L32768.jsonl\ndate: %s\n' "$(date -Is)" > $X/results/finalize.done
echo "finalize done"
