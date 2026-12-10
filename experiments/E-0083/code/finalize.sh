#!/bin/bash
# needs a "done" end line for the three lanes; then analyze83.py; a cell short of 50 items (deadline) is listed and exits 4
cd /SSD/actquant_rloop/work/rloop/experiments/E-0083; source code/env.sh
IDS="E-0083-full-a E-0083-full-b E-0083-full-c"
for r in $IDS; do grep -q "\"run_id\": \"$r\", \"event\": \"end\", \"status\": \"done\"" jobs.jsonl || { echo "not done: $r"; exit 2; }; done
python code/analyze83.py --raw results/raw --dest results --n 50; rc=$?
[ $rc = 0 ] || { echo "incomplete cells (see above); tables written from what exists"; exit 4; }
{ echo "finalized $(date -Is)"; for r in $IDS; do echo $r; done; } > results/finalize.done
