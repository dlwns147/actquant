#!/bin/bash
# finalize.sh: every launched job of the full run must have a done end line; then finalize81.py (merges the thinking halves,
# checks cells / configs / reference reproduction) writes per_unit.jsonl etc.; finalize.done lists the run ids.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0081 || exit 1
source code/env.sh
rm -f results/finalize.done
python3 - <<'P' || exit 2
import json, sys
last = {}
for l in open("jobs.jsonl"):
    d = json.loads(l)
    if d.get("event") == "end": last[d["run_id"]] = d["status"]
miss = [r for r in ("E-0081-think-a", "E-0081-think-b", "E-0081-nothink", "E-0081-ref") if last.get(r) != "done"]
sys.exit(f"not done: {miss}" if miss else 0)
P
python code/finalize81.py || exit 3
printf 'finalized %s\nE-0081-think-a\nE-0081-think-b\nE-0081-nothink\nE-0081-ref\n' "$(date -Is)" > results/finalize.done
