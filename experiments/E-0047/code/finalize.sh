#!/bin/bash
# finalize.sh — pull the gs15 results of the full run, build results/{outputs,per_unit}.jsonl, metrics.json, summary.md
# (stdlib-only JSON pass, seconds), and write results/finalize.done with the run ids used. Refuses while a run is
# missing its rows.
set -u -o pipefail
P=/login2-data/leesangjun/SJ/actquant/rloop; E=E-0047; R=$P/experiments/$E/results
cd $P || exit 1
bash tools/gs15/pull.sh $E || exit 1
need=("$R/c0145_Qwen3.5-4B/sel_summary.json" "$R/c0145_Qwen3.5-4B/main_rows_a0of1.jsonl" "$R/c0145_Qwen3.5-4B/main_rows_b0of1.jsonl"
      "$R/c0145_Qwen3.5-4B/restore_rows_0of1.jsonl" "$R/c0145_Nemotron-3-Nano-4B/main_rows_a0of1.jsonl"
      "$R/c0146/alloc.json" "$R/c0146/eval_rows.jsonl")
for f in "${need[@]}"; do [ -s "$f" ] || { echo "missing $f"; exit 2; }; done
python3 experiments/$E/code/finalize.py $R || exit 3
ids=$(grep -o '"run_id": "E-0047-full[^"]*"' experiments/$E/jobs.jsonl | sort -u | cut -d'"' -f4 | tr '\n' ' ')
echo "finalized $(date -Is) from runs: $ids" > $R/finalize.done
cat $R/finalize.done
