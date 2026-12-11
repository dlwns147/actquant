#!/bin/bash
# finalize.sh — pull the gs15 results of the full run, check every shard finished (EXIT 0 in its log, all phase files
# present), build results/{per_unit,outputs}.jsonl, metrics.json, summary.md (stdlib only, seconds; runs on the login node)
# and write results/finalize.done with the run ids used. Then: python scripts/score.py experiments/E-0050 --out experiments/E-0050/verdict.json
set -u -o pipefail
P=/login2-data/leesangjun/SJ/actquant/rloop; E=E-0050; R=$P/experiments/$E/results
NSH=${NSH:?set NSH to the number of full shards (see jobs.jsonl E-0050-full-s*)}
cd $P || exit 1
bash tools/gs15/pull.sh $E || exit 1
[ -s $R/calib/alloc50.json ] || { echo "missing calib/alloc50.json"; exit 2; }
for k in $(seq 0 $((NSH - 1))); do
  for ph in trace tf mech gen; do [ -s $R/$ph/shard$k.jsonl ] || { echo "missing $ph/shard$k.jsonl"; exit 2; }; done
  # the shard's log: E-0050-full-s<k>.log, or E-0050-full-s<k>-g<gpu>.log when launch_rest.sh moved it to another GPU
  cat $R/logs/E-0050-full-s$k.log $R/logs/E-0050-full-s$k-g*.log 2>/dev/null | grep -q '^EXIT 0' || { echo "shard $k not finished (no EXIT 0)"; exit 2; }
done
python3 experiments/$E/code/finalize50.py --res $R --expect_items 300 --expect_mech 100 > $R/finalize.log 2>&1 || { tail -3 $R/finalize.log; exit 3; }
ids=$(grep -o '"run_id": "E-0050-\(full\|sanity2\)[^"]*"' experiments/$E/jobs.jsonl | sort -u | cut -d'"' -f4 | tr '\n' ' ')
echo "finalized $(date -Is) from runs: $ids" > $R/finalize.done
cat $R/finalize.done
