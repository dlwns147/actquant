#!/bin/bash
# E-0055 finalize (CPU, run after every E-0055-full-* job wrote EXIT 0):
#   merge shards -> results/raw/{fp16,knapsack,s0le}.jsonl (727 unique questions each, checked),
#   fixtures (must pass) -> results/fixtures.txt, code/verdict.py (B 10,000, seed 55) -> results/registered_verdict.json +
#   item_table.jsonl, code/make_outputs.py -> per_unit.jsonl, metrics.json, outputs.jsonl, breakdown.json,
#   results/finalize.done (run ids used), scripts/score.py -> verdict.json.
set -e
export PYTHONDONTWRITEBYTECODE=1
E=/SSD/actquant_rloop/work/rloop/experiments/E-0055; R=$E/results; S=$R/raw/shards
cd $E
python3 - <<'EOF'
import json, glob, os, collections
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0055'; S = f'{E}/results/raw/shards'
N = {'icl_trec_coarse': 175, 'icl_trec_fine': 152, 'icl_banking77': 200, 'icl_clinic150': 200}
for arm in ('fp16', 'knapsack', 's0le'):
    recs = {}
    for f in sorted(glob.glob(f'{S}/{arm}*.jsonl')):
        for l in open(f):
            if l.strip():
                r = json.loads(l); recs.setdefault(r['h'], l if l.endswith('\n') else l + '\n')
    c = collections.Counter(json.loads(l)['task'] for l in recs.values())
    assert dict(c) == N, f'{arm}: {dict(c)} != {N}'
    with open(f'{E}/results/raw/{arm}.jsonl', 'w') as fo:
        fo.writelines(recs.values())
    print(arm, dict(c), 'merged')
EOF
python3 -u code/test_fixtures.py --B 10000 > $R/fixtures.txt 2>&1 || { echo "fixtures FAILED (results/fixtures.txt)"; exit 1; }
tail -1 $R/fixtures.txt
python3 -u code/verdict.py --raw $R/raw --out $R --B 10000 --seed 55 > $R/logs/verdict.log 2>&1
tail -1 $R/logs/verdict.log
python3 -u code/make_outputs.py --raw $R/raw --res $R
{
  echo "finalized $(date -Iseconds)"
  grep -o '"run_id": "E-0055-full-[a-z0-9-]*", "status": "done"' $E/jobs.jsonl | sort -u
} > $R/finalize.done
cd /SSD/actquant_rloop/work/rloop && python3 scripts/score.py experiments/E-0055 --out experiments/E-0055/verdict.json
echo "finalize ok"
