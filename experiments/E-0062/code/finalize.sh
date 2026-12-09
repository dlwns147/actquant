#!/bin/bash
# E-0062 finalize: raw rows (/SSD/actquant_rloop/E-0062/raw) -> results/per_unit.jsonl, metrics.json, outputs.jsonl; writes
# results/finalize.done (listing the full-run ids found in the raw rows) only when all 43 configs x 600 items and every J exist.
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0062; RAW=/SSD/actquant_rloop/E-0062/raw
RIDS=$(python3 -c "
import json,glob
s=set()
for f in glob.glob('$RAW/*.jsonl'):
    if f.endswith('timing.jsonl'): continue
    for x in open(f): s.add(json.loads(x).get('run_id'))
print(','.join(sorted(r for r in s if r)))")
python3 $E/code/finalize.py $RAW $E/results --require_complete --run_ids "$RIDS"
