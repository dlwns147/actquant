#!/bin/bash
# E-0044 finalize: raw generation + panel outputs -> results/per_unit.jsonl, metrics.json, breakdown.json, outputs.jsonl;
# writes results/finalize.done (run ids used) on success. Rev 6: last step of code/full.sh (run E-0044-full); or anywhere with python3.
set -e
E=${E:-/SSD/actquant_rloop/work/rloop/experiments/E-0044}
R=$E/results
python3 - <<'EOF'
import json, os
E = os.environ.get("E", "/SSD/actquant_rloop/work/rloop/experiments/E-0044")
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
  echo "E-0044-full (gen a0-a9, select, panel a0-a9; code/full.sh)"
  echo "E-0044-smoke7-tf5 (results/heads: FP16 (torch.float16) head identification, global top-N ta, FP16 sanity; tf5 on gs15)"
} > $R/finalize.done
cat $R/registered_verdict.json | python3 -c "import json,sys; r=json.load(sys.stdin); print('registered rows as written:', r['verdict'], r['kill_reasons'])"
echo "finalize ok"
