#!/bin/bash
# finalize.sh: both arm jobs need a done end line; then finalize86.py writes per_unit.jsonl etc.; finalize.done lists the run ids.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0086 || exit 1
source code/env.sh
rm -f results/finalize.done
python3 - <<'P' || exit 2
import json, sys
last = {}
for l in open("jobs.jsonl"):
    d = json.loads(l)
    if d.get("event") == "end": last[d["run_id"]] = d["status"]
miss = [r for r in ("E-0086-awqonly", "E-0086-awqclipstd") if last.get(r) != "done"]
sys.exit(f"not done: {miss}" if miss else 0)
P
python code/finalize86.py || exit 3
printf 'finalized %s\nE-0086-awqonly\nE-0086-awqclipstd\n' "$(date -Is)" > results/finalize.done
