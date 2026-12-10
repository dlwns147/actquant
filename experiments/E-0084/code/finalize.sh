#!/bin/bash
# E-0084 finalize: needs a "done" end line for E-0084-full-a2k3 and E-0084-full-a2mix; writes results/{per_unit.jsonl,
# outputs.jsonl, metrics.json, tables.md, examples.md} (300 rows per arm x run, exits non-zero on a shortfall) and
# results/finalize.done. Then (PI): python scripts/score.py experiments/E-0084
set -u
cd /SSD/actquant_rloop/work/rloop/experiments/E-0084
source code/env.sh
IDS="E-0084-full-a2k3 E-0084-full-a2mix"
for r in $IDS; do
  python3 -c 'import json,sys; r=sys.argv[1]; L=[json.loads(x) for x in open("jobs.jsonl")]; sys.exit(0 if any(d.get("run_id")==r and d.get("status")=="done" and "rc" in d for d in L) else 1)' $r || { echo "not done: $r"; exit 2; }
done
python code/finalize84.py --raw results/raw/gsm --dest results --expect 300 || exit 4
{ echo "finalized $(date -Is)"; for r in $IDS; do echo $r; done; } > results/finalize.done
echo "finalize ok"
