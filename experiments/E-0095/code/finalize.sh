#!/bin/bash
# finalize.sh: both full lanes need a done end line; then finalize95.py (per_unit.jsonl, metrics.json, tables.md, outputs.jsonl, examples.md); finalize.done lists the run ids.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0095 || exit 1
source code/env.sh; rm -f results/finalize.done
python3 - <<'P' || exit 2
import json, sys
last = {}
for l in open("jobs.jsonl"):
    d = json.loads(l)
    if d.get("event") == "end": last[d["run_id"]] = d["status"]
miss = [r for r in ("E-0095-full-A", "E-0095-full-B") if last.get(r) != "done"]
sys.exit(f"not done: {miss}" if miss else 0)
P
python code/finalize95.py || exit 3
printf 'finalized %s\nE-0095-full-A\nE-0095-full-B\n' "$(date -Is)" > results/finalize.done
