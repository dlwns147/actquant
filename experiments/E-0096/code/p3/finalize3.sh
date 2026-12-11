#!/bin/bash
# p3 finalize: wait until both p3 jobs wrote their end line, then analyze3.py on results/p3/full (writes p3_table.md, p3_summary.json, analyze3.log).
X=/SSD/actquant_rloop/work/rloop/experiments/E-0096; cd $X || exit 1
until [ $(grep -cE '"run_id": "E-0096-p3-[ab]", "event": "end"' jobs.jsonl) -ge 2 ]; do sleep 60; done
source code/env.sh; python code/p3/analyze3.py results/p3/full > results/p3/full/analyze3.log 2>&1; echo "finalize3 rc $?"
