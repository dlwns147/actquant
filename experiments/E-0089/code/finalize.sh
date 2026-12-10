#!/bin/bash
# E-0089: after every launched full-run job has a "done" end line: score, tables, finalize.done. Exit 2 = a job not done, 4 = an arm is short.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0089; source code/env.sh
IDS=$(python3 -c "import json; print(' '.join(sorted({json.loads(l)['run_id'] for l in open('jobs.jsonl') if '-smoke-' not in json.loads(l)['run_id']})))")
for r in $IDS; do grep -q "\"run_id\": \"$r\", \"event\": \"end\", \"status\": \"done\"" jobs.jsonl || { echo "not done: $r"; exit 2; }; done
(cd $TF5 && python $E89/code/finalize89.py $RAW $E89/results) > results/finalize.log 2>&1; rc=$?
[ $rc = 0 ] || { echo "finalize89 rc $rc (see results/finalize.log)"; exit $rc; }
{ echo "finalized $(date -Is)"; for r in $IDS; do echo $r; done; } > results/finalize.done
