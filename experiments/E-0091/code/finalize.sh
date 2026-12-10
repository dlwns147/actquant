#!/bin/bash
# E-0091 finalize (rev 6): raw6 -> results/{per_unit,outputs}.jsonl, metrics.json, tables.md; results/finalize.done (run ids) only when every
# planned item (order < 8 + n per plan6.json) x arm row exists (dense 5 arms, hybrid 3 arms). Safe to re-run (lanes call it under flock).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
R=/SSD/actquant_rloop/E-0091/raw6
python3 code/finalize5.py --raw $R --res results > results/finalize.out 2>&1 || { echo "finalize5 failed"; exit 1; }
python3 - <<'PY' || exit 0
import json, os, sys
R = '/SSD/actquant_rloop/E-0091/raw6'; miss = {}; n = json.load(open('results/plan6.json'))['n_rest']
for m, arms in (('dense', ['fp16', 'w4kv4', 'w4kv2', 'knap5.155', 'grid5.155']), ('hybrid', ['fp', 'kv4', 'kv2'])):
    ids = {x['id'] for x in json.load(open(f'/SSD/actquant_rloop/E-0091/items/r5_{m}.json')) if x['order'] < 8 + n[m][x['cell']]}
    for a in arms:
        fn = f'{R}/{m}/{a}.jsonl'; got = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
        if ids - got: miss[f'{m}:{a}'] = len(ids - got)
if miss: print('incomplete', miss); sys.exit(1)
runs = sorted({json.loads(l)['run_id'] for l in open('jobs.jsonl') if '"E-0091-r6-' in l and 'smoke' not in l})
open('results/finalize.done', 'w').write('\n'.join(runs) + '\n'); print('complete', runs)
PY
cd ../.. && python3 scripts/score.py experiments/E-0091 --out experiments/E-0091/verdict.json > experiments/E-0091/results/score.out 2>&1; true
