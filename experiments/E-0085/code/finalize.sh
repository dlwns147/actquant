#!/bin/bash
# after the six full-run jobs have a "done" end line: score, tables, finalize.done. Exit 2 = a job not done, 4 = a cell is short.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0085; source code/env.sh
IDS="E-0085-full-g6 E-0085-full-g7"
for r in $IDS; do grep -q "\"run_id\": \"$r\", \"event\": \"end\", \"status\": \"done\"" jobs.jsonl || { echo "not done: $r"; exit 2; }; done
(cd $TF5 && python $E85/code/finalize85.py $RAW $E85/results) > results/finalize.log 2>&1; rc=$?
[ $rc = 0 ] || { echo "finalize85 rc $rc (see results/finalize.log)"; exit $rc; }
{ echo "finalized $(date -Is)"; for r in $IDS; do echo $r; done; } > results/finalize.done
