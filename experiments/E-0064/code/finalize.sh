#!/bin/bash
# E-0064 finalize: requires all 12 E-0064-full-* jobs ended done in jobs.jsonl; aggregates results/full/raw into
# results/{per_unit.jsonl, outputs.jsonl, metrics.json, table.md} and writes results/finalize.done with the run ids
# (aggregate.py --full validates first: every model x arm has exactly one test row per verdict draw id, else exit 2 with
# nothing written, no flags, no finalize.done).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0064
source code/env.sh
RIDS=""
for m in 4B 2B; do for a in rtn8 weyl8 ef8 ef62 pace48 fp; do
  r=E-0064-full-$m-$a
  grep -q "\"run_id\": \"$r\", \"status\": \"done\"" jobs.jsonl || { echo "$r not done"; exit 1; }
  RIDS="$RIDS $r"
done; done
python code/aggregate.py results --full --raw results/full/raw $RIDS
