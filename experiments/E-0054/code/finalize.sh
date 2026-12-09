#!/bin/bash
# E-0054 finalize: check every full-run job ended done, build results/per_unit.jsonl etc., write results/finalize.done.
cd /SSD/actquant_rloop/work/rloop
E=experiments/E-0054
IDS="E-0054-gsm8k-4b-fp E-0054-gsm8k-4b-kv4 E-0054-gsm8k-4b-s8 E-0054-gsm8k-4b-s8ef E-0054-gsm8k-2b-fp E-0054-gsm8k-2b-kv4 E-0054-gsm8k-2b-s8 E-0054-gsm8k-2b-s8ef E-0054-niah-pace-4b-r2 E-0054-niah-pace-2b E-0054-trace-4b E-0054-pace-pub-4b E-0054-pace-pub-2b E-0054-pace-pub2-2b E-0054-pace-pub2-4b E-0054-gsm8k-4b-joint E-0054-gsm8k-2b-joint"
for r in $IDS; do
  grep -q "\"run_id\": \"$r\", \"status\": \"done\"" $E/jobs.jsonl || { echo "not done: $r"; exit 1; }
done
python $E/code/finalize.py --root $E/results --require-full || exit 2
echo "$IDS" | tr ' ' '\n' > $E/results/finalize.done
