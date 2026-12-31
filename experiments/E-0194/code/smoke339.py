"""smoke339.py (container; numpy; step 339), after s339o, s339c, s339 and ref339.py. -> 'smoke339 PASS' | 'smoke339 FAIL'
 1 two C8 rows: the new program (s339c) = the old one (s339o), tokens and step records bit for bit          2 s339: every row ran to its end or stopped, records finite
 3 the EE rows against the model's own forward pass: mean |difference of log-prob| < 0.05 (a shifted or wrong path gives far more); the numbers are in the log, read them"""
import json, sys, numpy as np

O = '/SSD/actquant_rloop/E-0194/b'
rd = lambda n: [json.loads(l) for l in open(f'{O}/{n}.jsonl')]
bad = []
a, b = rd('s339o'), rd('s339c')
for x, y in zip(a, b):
    n = next((i for i, (u, v) in enumerate(zip(x['gen'], y['gen'])) if u != v), min(len(x['gen']), len(y['gen'])))
    print(f'[smoke339] old / new program, {x["rid"]}: {len(x["gen"])} / {len(y["gen"])} tokens, the same first {n}; step records equal {x["st"] == y["st"]}')
    if x['gen'] != y['gen'] or x['st'] != y['st']:
        bad.append(('C8 is not reproduced', x['rid'], n))
assert len(a) == len(b) == 2
for y in rd('s339'):
    if not (len(y['gen']) == y['n_end'] or y['stopped']) or not np.isfinite(np.array(y['st'], float)).all():
        bad.append(('row', y['rid'], len(y['gen']), y['n_end']))
R = json.load(open(f'{O}/s339.ref339.json'))
ee = [v for v in R.values() if v['kind'] == 'EE']
m = sum(v['mean'] * v['n'] for v in ee) / sum(v['n'] for v in ee)
print(f'[smoke339] EE against the model: mean |difference| {m:.4f}, max {max(v["max"] for v in ee):.3f}')
if not (len(ee) == 2 and m < .05):
    bad.append(('EE is far from the model', m))
for x in bad:
    print('[smoke339]', x)
print('smoke339', 'PASS' if not bad else 'FAIL')
sys.exit(bool(bad))
