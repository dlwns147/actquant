#!/bin/bash
# E-0056 finalize: raw gen + arms outputs -> results/per_unit.jsonl, metrics.json, breakdown.json, outputs.jsonl,
# registered_verdict.json; checks completeness (100 prompts per allocation, every eligible event in arms, frozen heads
# sha on every row, prompt hashes = the scanned fresh set); writes results/finalize.done with the run ids used.
# Then score.py (kit) -> verdict.json. Run from anywhere.
set -e
E=/SSD/actquant_rloop/work/rloop/experiments/E-0056
R=$E/results
python3 - <<'PY'
import json, hashlib
R = "/SSD/actquant_rloop/work/rloop/experiments/E-0056/results"
sha = open(R + "/heads/heads.sha256").read().split()[0]
assert hashlib.sha256(open(R + "/heads/heads.json", "rb").read()).hexdigest() == sha
scan = {(r["alloc"], r["item"]): r["prompt_hash"] for r in json.load(open(R + "/prompt_scan.json"))["rows"]}
n_ev = 0
for a in range(10):
    g = [json.loads(l) for l in open(f"{R}/raw/gen/gen_{a}.jsonl") if l.strip()]
    assert sorted(r["item"] for r in g) == list(range(100)), f"gen {a}: {len(g)} rows"
    assert all(r["heads_sha256"] == sha and r["prompt_hash"] == scan[(a, r["item"])] for r in g), f"gen {a}: heads/prompt hash"
    want = {r["item"] for r in g if r["event"] and r["event"]["eligible"]}
    got = [json.loads(l)["item"] for l in open(f"{R}/raw/arms/arms_{a}.jsonl") if l.strip()] if want else []
    assert sorted(got) == sorted(want), f"arms {a}: {len(got)} rows for {len(want)} events"
    n_ev += len(want)
print(f"raw outputs complete: {n_ev} eligible events")
PY
python3 -u $E/code/aggregate.py --gen $R/raw/gen --arms $R/raw/arms --heads $R/heads --out $R
{
  echo "finalized $(date -Iseconds)"
  echo "E-0056-full-b5155 (gen + arms allocations 0-4, GPU 2)"
  echo "E-0056-full-b5762 (gen + arms allocations 5-9, GPU 5)"
  echo "E-0056-heads2 (results/heads: FP16 head scores, S/G/R draws, FP16 sanity; sha $(cut -d' ' -f1 $R/heads/heads.sha256))"
} > $R/finalize.done
cd /SSD/actquant_rloop/work/rloop && python3 scripts/score.py experiments/E-0056 --out experiments/E-0056/verdict.json | tail -5
echo "finalize ok"
