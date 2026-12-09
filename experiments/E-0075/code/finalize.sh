#!/bin/bash
# Turns results/score + results/replay into per_unit.jsonl, metrics.json, outputs.jsonl, table.md; writes finalize.done.
set -e
source /SSD/actquant_rloop/work/rloop/experiments/E-0075/code/env.sh
cd $E75/code
python3 analyze.py --res $E75/results --replay_dir $E75/results/replay > $E75/results/logs/analyze.log 2>&1
echo "run_ids: E-0075-pipe ($(date -Is))" > $E75/results/finalize.done
cd /SSD/actquant_rloop/work/rloop && python scripts/score.py experiments/E-0075 --out experiments/E-0075/verdict.json > $E75/results/logs/score_py.log 2>&1 || true
