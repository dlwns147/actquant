#!/bin/bash
# E-0066 finalize: raw full-run outputs -> results/{per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, examples.md}
# Requires every registered run's end line "done" in jobs.jsonl; writes results/finalize.done listing the run ids.
set -e
cd /SSD/actquant_rloop/work/rloop
source experiments/E-0066/code/env.sh
source $E66/code/configs.sh
IDS=()
for cfg in "${CONFIGS[@]}"; do set -- $cfg; IDS+=("E-0066-full-$1-$2-$3"); done
for r in "${IDS[@]}"; do
  grep -q "\"run_id\": \"$r\", \"status\": \"done\"" $E66/jobs.jsonl || { echo "run $r not done"; exit 1; }
done
python $E66/code/finalize66.py $E66/results/full --caps 4096,8192,16384,32768 --require_n 100
for f in per_unit.jsonl outputs.jsonl metrics.json tables.md examples.md; do cp $E66/results/full/$f $E66/results/$f; done
printf '%s\n' "${IDS[@]}" > $E66/results/finalize.done
echo finalize ok
