#!/bin/bash
# E-0074 finalize: analysis.py over results/raw -> results/{per_unit.jsonl, metrics.json, table.md, outputs.jsonl},
# score.py -> verdict.json (none: feasibility, no predictions block), results/finalize.done.
set -e
cd /SSD/actquant_rloop/work/rloop; source experiments/E-0074/code/env.sh; R=$E74/results
for a in bf16 U F S gpw; do [ -s $R/raw/greedy/$a.info.json ] || { echo "missing greedy $a"; exit 2; }; done
for a in F S gpw; do [ -s $R/raw/sample/$a.info.json ] || echo "note: sample $a missing (analysis runs without it)"; done
cd $E74/code && python analysis.py $R > $R/analysis.log 2>&1
cd /SSD/actquant_rloop/work/rloop && python scripts/score.py experiments/E-0074 --out experiments/E-0074/verdict.json > $R/score.out 2>&1 || true
grep -h '"run_id": "E-0074-chain' $E74/jobs.jsonl | grep '"status"' > $R/finalize.done
echo ok
