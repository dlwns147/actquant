#!/bin/bash
# finalize.sh — pull the gs15 results of the full run, check every shard finished, build results/{per_unit,outputs}.jsonl,
# metrics.json, summary.md (stdlib-only pass, seconds) and write results/finalize.done with the run ids used.
set -u -o pipefail
P=/home1/leesangjun/SJ/actquant/rloop; E=E-0049; R=$P/experiments/$E/results; NSH=${NSH:-6}
cd $P || exit 1
# NO_PULL=1: re-score the results already pulled here (exec_3 fix round; gs15 copy was cleaned by exec_2)
[ -n "${NO_PULL:-}" ] || bash tools/gs15/pull.sh $E || exit 1
[ -s $R/calib/alloc.json ] || { echo "missing calib/alloc.json"; exit 2; }
for k in $(seq 0 $((NSH - 1))); do
  for ph in trace tf gen lookup; do [ -s $R/$ph/shard$k.jsonl ] || { echo "missing $ph/shard$k.jsonl"; exit 2; }; done
  grep -q '^EXIT 0' $R/logs/E-0049-full-s$k.log || { echo "shard $k not finished (no EXIT 0)"; exit 2; }
done
python3 experiments/$E/code/finalize.py --res $R --expect_items 200 > $R/finalize.log 2>&1 || { tail -3 $R/finalize.log; exit 3; }
ids=$(grep -o '"run_id": "E-0049-full[^"]*"' experiments/$E/jobs.jsonl | sort -u | cut -d'"' -f4 | tr '\n' ' ')
echo "finalized $(date -Is) from runs: $ids" > $R/finalize.done
cat $R/finalize.done
