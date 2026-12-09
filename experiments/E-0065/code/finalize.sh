#!/bin/bash
# E-0065 finalize: raw outputs of the 10 dev runs -> results/per_unit.jsonl, metrics.json, summary / examples / failure
# tables, outputs.jsonl; writes results/finalize.done with the run ids used.
set -e
source /SSD/actquant_rloop/work/rloop/experiments/E-0065/code/env.sh
cd $E65
n=$(ls results/full/raw/*_greedy.jsonl results/full/raw/*_sampled.jsonl | wc -l); [ "$n" = 10 ] || { echo "expected 10 raw files, got $n"; exit 1; }
python code/finalize.py results/full
cp results/full/per_unit.jsonl results/per_unit.jsonl
cp results/full/metrics.json results/metrics.json
python code/examples.py results > /dev/null
python code/failtypes.py results > /dev/null
grep -o '"run_id": "E-0065-dev-[^"]*", "status": "done"' jobs.jsonl | cut -d'"' -f4 | sort -u > results/finalize.done
[ $(wc -l < results/finalize.done) = 10 ] || { echo "not all 10 runs done"; exit 1; }
