#!/bin/bash
# E-0044 finalize: raw generation + panel outputs -> results/per_unit.jsonl, metrics.json, breakdown.json, outputs.jsonl;
# writes results/finalize.done (run ids used) on success. Rev 6: runs on gs15 as run E-0044-finalize (tools/gs15/run.sh, tf5
# image; /NAS/SJ is the pushed mirror), started by code/drive.sh after the 10 panel runs; or anywhere with python3.
set -e
E=${E:-/NAS/SJ/actquant/rloop/experiments/E-0044}
R=$E/results
python3 - <<'EOF'
import json, os
E = os.environ.get("E", "/NAS/SJ/actquant/rloop/experiments/E-0044")
R = E + "/results"
panel = json.load(open(R + "/raw/panel/panel.json"))
for a in range(10):
    g = [l for l in open(f"{R}/raw/gen/gen_{a}.jsonl") if l.strip()]
    assert len({json.loads(l)["item"] for l in g}) == 100, f"gen {a}: {len(g)} rows"
    want = set(panel.get(str(a), []))
    p = f"{R}/raw/panel/panel_{a}.jsonl"
    got = {json.loads(l)["item"] for l in open(p) if l.strip()} if os.path.exists(p) else set()
    assert want <= got, f"panel {a}: missing {sorted(want - got)[:5]}"
print("raw outputs complete")
EOF
python3 -u $E/code/aggregate.py --gen $R/raw/gen --panel $R/raw/panel --heads $R/heads --out $R --allocs 0-9
{
  echo "finalized $(date -Iseconds)"
  for a in 0 1 2 3 4 5 6 7 8 9; do echo "E-0044-gen-a$a"; done
  echo "E-0044-select"
  for a in 0 1 2 3 4 5 6 7 8 9; do echo "E-0044-panel-a$a"; done
  echo "E-0044-smoke5 (results/heads: FP16 head identification + FP16 sanity, tf5 on gs15)"
} > $R/finalize.done
echo "finalize ok"
