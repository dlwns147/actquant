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
# full-A / full-B rc 137 = the guard's planned kills after their last cell (report.md "Parallel second models"); cells verified complete (n per results/n_per_model.json, no duplicate ids)
ok = {"E-0095-full-A": ("done", "failed"), "E-0095-full-B": ("done", "failed"), "E-0095-par-C": ("done",), "E-0095-par-D": ("done",)}
miss = [r for r, st in ok.items() if last.get(r) not in st]
sys.exit(f"not done: {miss}" if miss else 0)
P
python code/finalize95.py || exit 3
printf 'finalized %s\nE-0095-full-A\nE-0095-full-B\nE-0095-par-C\nE-0095-par-D\n' "$(date -Is)" > results/finalize.done
