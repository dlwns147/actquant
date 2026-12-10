#!/bin/bash
# E-0091 finalize (exec 12): combines the finished raw rows into /SSD/actquant_rloop/E-0091/raw_final (symlinks), runs finalize5 -> results/,
# writes results/finalize.done only when every planned id x arm exists; then score.py -> verdict.json.
# dense: fp16 / w4kv4 / w4kv2 = raw6; knap5.155 / grid5.155 = raw9 (frozen E-0085 picks); hybrid: fp = raw10, kv4 = raw11 kv4, kv2 = raw11 kv2p (W4+KV2+PACE48).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
R=/SSD/actquant_rloop/E-0091; F=$R/raw_final; rm -rf $F; mkdir -p $F/dense $F/hybrid
for a in fp16 w4kv4 w4kv2; do ln -s $R/raw6/dense/$a.jsonl $F/dense/$a.jsonl; done
for a in knap5.155 grid5.155; do ln -s $R/raw9/dense/$a.jsonl $F/dense/$a.jsonl; done
ln -s $R/raw10/hybrid/fp.jsonl $F/hybrid/fp.jsonl; ln -s $R/raw11/hybrid/kv4.jsonl $F/hybrid/kv4.jsonl; ln -s $R/raw11/hybrid/kv2p.jsonl $F/hybrid/kv2.jsonl
python3 code/finalize5.py --raw $F --res results > results/finalize.out 2>&1 || { echo "finalize5 failed"; exit 1; }
python3 - <<'PY'
import json
L = [json.loads(l) for l in open('results/per_unit.jsonl')]
for r in L:
    p = r['group'].split(':')[0] + '|'
    if not r['unit'].startswith(p): r['unit'] = p + r['unit']   # same item id exists in dense and hybrid (different models): make units unique for score.py
open('results/per_unit.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in L))
PY
python3 - <<'PY' || exit 1
import json, os, sys
F = '/SSD/actquant_rloop/E-0091/raw_final'; miss = {}; n = json.load(open('results/plan6.json'))['n_rest']
for m, arms in (('dense', ['fp16', 'w4kv4', 'w4kv2', 'knap5.155', 'grid5.155']), ('hybrid', ['fp', 'kv4', 'kv2'])):
    ids = {x['id'] for x in json.load(open(f'/SSD/actquant_rloop/E-0091/items/r5_{m}.json')) if x['order'] < 8 + n[m][x['cell']]}
    for a in arms:
        got = {json.loads(l)['id'] for l in open(f'{F}/{m}/{a}.jsonl')}
        if ids - got: miss[f'{m}:{a}'] = len(ids - got)
if miss: print('incomplete', miss); sys.exit(1)
runs = sorted({json.loads(l)['run_id'] for l in open('jobs.jsonl') if any(k in l for k in ('E-0091-r6-', 'E-0091-r7-g', 'E-0091-r8-g', 'E-0091-k9-', 'E-0091-h10-', 'E-0091-h11-')) and 'smoke' not in l})
open('results/finalize.done', 'w').write('\n'.join(runs) + '\n'); print('complete', runs)
PY
cd ../.. && python3 scripts/score.py experiments/E-0091 --out experiments/E-0091/verdict.json > experiments/E-0091/results/score.out 2>&1; true
