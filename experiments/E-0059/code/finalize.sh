#!/bin/bash
# E-0059 finalize: rows -> results/full/{per_unit.jsonl, metrics.json, summary.json, tables.md}; copies per_unit.jsonl,
# summary.json and outputs.jsonl (every generated answer with its signals) to results/; writes results/finalize.done.
# Usage: bash code/finalize.sh <base: 3|2>
set -eu
B=${1:?base bits}
X=/SSD/actquant_rloop/work/rloop/experiments/E-0059
cd $X
python code/step1_summary.py results/step1 > results/step1/summary.txt
python code/aggregate59.py --dir results/full --arms-file results/arms_b$B.json --fisher-cost results/fisher_b$B/fisher_cost.json \
  --sanity results/sanity_b$B.json --base base$B > results/full/aggregate.out
cp results/full/per_unit.jsonl results/per_unit.jsonl
cp results/full/summary.json results/summary.json
cat results/full/rows_*.jsonl > results/outputs.jsonl
python - <<'PY'
import json
rows = [json.loads(x) for x in open("results/outputs.jsonl")]
n = {}
for r in rows:
    n[(r["task"], r["arm"])] = n.get((r["task"], r["arm"]), 0) + 1
bad = {k: v for k, v in n.items() if v < 100}
assert not bad, bad
PY
python code/examples59.py > /dev/null
grep -h '"run_id"' jobs.jsonl | python -c "import sys,json; print('\n'.join(sorted({json.loads(l)['run_id'] for l in sys.stdin if json.loads(l).get('run_id','').startswith('E-0059-p')})))" > results/finalize.done
echo "finalize ok: $(wc -l < results/per_unit.jsonl) per_unit lines"
