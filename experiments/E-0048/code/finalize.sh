#!/bin/bash
# finalize.sh — pull gs15 results, build results/per_unit.jsonl, metrics.json, outputs.jsonl from results/full/steps_*.jsonl;
# writes results/finalize.done (run ids used) when every model has 16 configs x 32 prompts of arm new.
set -eu
cd /login2-data/leesangjun/SJ/actquant/rloop
bash tools/gs15/pull.sh E-0048 > /dev/null
cd experiments/E-0048
python3 code/aggregate.py results/full results > results/aggregate.txt
n=$(python3 -c "import json; d=json.load(open('results/metrics.json')); print(sum(v['prompts'] for k,v in d.items() if k.endswith('|new')))")
echo "arm-new prompt runs: $n (expected 3 x 16 x 32 = 1536)"
if [ "$n" = 1536 ]; then
  grep -o "\"run_id\": \"E-0048-full-[^\"]*-r2\"" jobs.jsonl | sort -u | cut -d'"' -f4 > results/finalize.done
  cd ../..; python3 scripts/score.py experiments/E-0048 --out experiments/E-0048/verdict.json || true
fi
