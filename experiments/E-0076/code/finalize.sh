#!/bin/bash
# E-0076 finalize: every arm that passes the gate must have a done think job; then finalize76.py; finalize.done lists run ids.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0076 || exit 1
source code/env.sh
rm -f results/finalize.done
T=$(python3 code/gate76.py --done) || exit 2
python3 - $T <<'P' || exit 2
import json, sys
L = [json.loads(x) for x in open("jobs.jsonl") if x.strip()]
last = {}
for d in L:
    if d.get("event") == "end": last[d["run_id"]] = d["status"]
miss = [t for t in sys.argv[1:] if last.get(f"E-0076-think-{t}") != "done"]
sys.exit(f"think not done: {miss}" if miss else 0)
P
python code/finalize76.py --raw results/raw/gsm --dest results --think "$(echo $T | tr ' ' ',')" --sanity results/sanity.json || exit 3
{ echo "finalized $(date -Is)"; python3 -c '
import json
s=[json.loads(x) for x in open("jobs.jsonl") if x.strip()]
print("\n".join(sorted({d["run_id"] for d in s if d.get("event")=="end" and d["status"]=="done" and d["run_id"].startswith(("E-0076-nothink-", "E-0076-think-"))})))'; } > results/finalize.done
