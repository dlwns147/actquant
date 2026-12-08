#!/bin/bash
# finalize.sh — (exec_5) check every byte-matched shard finished (EXIT 0), then build results/{per_unit,outputs}.jsonl,
# metrics.json, summary.md from all raw shard files (tf, gen, lookup of the original full run + tf_bm of the fix round)
# and write results/finalize.done with the run ids used. Local only (the gs15 pull step of exec_1-3 is gone).
set -u -o pipefail
P=/SSD/actquant_rloop/work/rloop; E=E-0049; R=$P/experiments/$E/results; NSH=6
cd $P || exit 1
[ -s $R/calib/alloc.json ] && [ -s $R/calib/alloc_bytes.json ] && [ -s $R/calib/w.pt ] || { echo "missing calib files"; exit 2; }
for k in $(seq 0 $((NSH - 1))); do
  for ph in trace tf gen lookup tf_bm; do [ -s $R/$ph/shard$k.jsonl ] || { echo "missing $ph/shard$k.jsonl"; exit 2; }; done
  grep -q '^EXIT 0' $R/logs/E-0049-bm-s$k.log || { echo "bm shard $k not finished (no EXIT 0)"; exit 2; }
done
python3 experiments/$E/code/finalize.py --res $R --expect_items 200 > $R/finalize.log 2>&1 || { tail -3 $R/finalize.log; exit 3; }
ids=$(grep -o '"run_id": "E-0049-\(full\|bm-s\)[^"]*"' experiments/$E/jobs.jsonl | sort -u | cut -d'"' -f4 | tr '\n' ' ')
echo "finalized $(date -Is) from runs: $ids" > $R/finalize.done
cat $R/finalize.done
