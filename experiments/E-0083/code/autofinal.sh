#!/bin/bash
# helper: finalize once all three lanes have an end line (done or failed); then stop
cd /SSD/actquant_rloop/work/rloop/experiments/E-0083
while [ "$(grep -c '"run_id": "E-0083-full-[abc]", "event": "end"' jobs.jsonl)" -lt 3 ]; do sleep 120; done
bash code/finalize.sh > results/finalize.log 2>&1
