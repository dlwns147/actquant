#!/bin/bash
# E-0068 finalize: needs a "done" end line in jobs.jsonl for each of the 18 registered run ids (code/launch.sh), then
#  memory68.py  -> results/memory.json (endpoint 4; PACE bits from a4's think run info)
#  finalize68.py -> results/{per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, examples.md} (expects 300 GSM8K rows
#                   per arm x run and 100 rows per arm x long-context task; exits non-zero on any shortfall)
# and on success writes results/finalize.done listing the run ids used. Then (PI): python scripts/score.py experiments/E-0068
set -u
cd /SSD/actquant_rloop/work/rloop/experiments/E-0068
source code/env.sh
IDS=""
for a in a0 a1 a2 a3 a4 a5 a6; do IDS="$IDS E-0068-think-$a E-0068-nothink-$a"; done
IDS="$IDS E-0068-lc-mk16k E-0068-lc-lk16k E-0068-lc-mk64k E-0068-lc-lk64k"
miss=""
for r in $IDS; do
  python3 -c 'import json,sys; r=sys.argv[1]; L=[json.loads(x) for x in open("jobs.jsonl")]; ids={r}|{d["run_id"] for d in L if d.get("event")=="supersedes" and d.get("supersedes")==r}; ok=any(d.get("run_id") in ids and d.get("status")=="done" and "rc" in d for d in L); sys.exit(0 if ok else 1)' $r || miss="$miss $r"
done
[ -z "$miss" ] || { echo "not done:$miss"; exit 2; }
python code/memory68.py --pace_info results/raw/gsm/a4_think_sample.info.json --out results/memory.json || exit 3
python code/finalize68.py --raw results/raw --dest results --expect_gsm 300 --expect_lc 100 --memory results/memory.json || exit 4
{ echo "finalized $(date -Is)"; for r in $IDS; do echo $r; done; } > results/finalize.done
echo "finalize ok"
