"""p1 table: kv4 rows of E-0090 (AWQ-only, no rotation, HF), E-0096 (awqclipstd, rotation, batch-invariant engine) and p1 (awqclipstd, no rotation, HF). Descriptive.
Scoring = E-0087 finalize87.score at cap 32768 (capped = 0). Paired bootstrap 95% CI (10000, seed 0) over common items. Writes results/p1/p1_table.md."""
import json, glob, sys, os
import numpy as np
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0087/code')
from finalize87 import score
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ['M4B'])
S = {'E90 kv4 (AWQ-only, no rot, HF)': glob.glob('/SSD/actquant_rloop/E-0090/raw/kv4_s?.jsonl'),
     'p1 kv4 (awqclipstd, no rot, HF)': glob.glob('/SSD/actquant_rloop/E-0096/p1/raw/kv4_s?.jsonl'),
     'E96 kv4 (awqclipstd, rot, batch-inv engine)': ['/SSD/actquant_rloop/E-0096/raw/kv4.jsonl']}
R = {}
for k, fs in S.items():
    d = {}
    for f in fs:
        for l in open(f):
            x = json.loads(l); r = score(x, 32768, tok)
            d[x['id']] = dict(acc=int(r['correct']), cap=int(r['hit_cap']), fin=int(r['ftype'] in ('correct', 'wrong_answer')), n=x['n_tokens'], ft=r['ftype'], lvl=x['level'], subj=x['subject'])
    R[k] = d
out = ['# p1 (descriptive, not part of the locked verdict). cap 32,768, capped = 0. E-0090 and p1 use the HF generate path (not batch-invariant); E-0096 uses the batch-invariant engine.', '',
       '| arm | n | acc | cap rate | finished acc (post-treatment) | mean tokens |', '|---|---|---|---|---|---|']
for k, d in R.items():
    v = list(d.values()); n = len(v)
    if not n: continue
    fin = [x['acc'] for x in v if x['fin']]
    out.append(f"| {k} | {n} | {100*np.mean([x['acc'] for x in v]):.1f} | {100*np.mean([x['cap'] for x in v]):.1f} | {100*np.mean(fin) if fin else float('nan'):.1f} (n={len(fin)}) | {np.mean([x['n'] for x in v]):.0f} |")
rng = np.random.default_rng(0)
def pair(a, b, key):
    ids = sorted(set(R[a]) & set(R[b]))
    if not ids: return 'no common items'
    z = np.array([R[a][i][key] - R[b][i][key] for i in ids], float); bs = rng.integers(0, len(z), (10000, len(z)))
    m = z[bs].mean(1); return f'{100*z.mean():+.1f} [{100*np.percentile(m,2.5):+.1f}, {100*np.percentile(m,97.5):+.1f}] (n={len(ids)})'
ks = list(R); e90, p1, e96 = ks
out += ['', '## Paired differences, points, 95% bootstrap CI', '', '| contrast | acc | cap rate |', '|---|---|---|']
for a, b, t in [(p1, e90, 'p1 - E90: weights only (AWQ-only -> awqclipstd), no rotation'), (e96, p1, 'E96 - p1: rotation + engine, same weights'), (e96, e90, 'E96 - E90: both')]:
    out.append(f"| {t} | {pair(a,b,'acc')} | {pair(a,b,'cap')} |")
out += ['', '## By level (acc %, n common to nothing: each arm its own items)', '', '| arm | ' + ' | '.join(f'L{i}' for i in range(1, 6)) + ' |', '|---|' + '---|' * 5]
for k, d in R.items():
    row = []
    for i in range(1, 6):
        v = [x['acc'] for x in d.values() if x['lvl'] == f'Level {i}']; row.append(f'{100*np.mean(v):.0f} (n={len(v)})' if v else '-')
    out.append(f'| {k} | ' + ' | '.join(row) + ' |')
out += ['', '## Failure types', '']
import collections
for k, d in R.items(): out.append(f'- {k}: ' + str(dict(collections.Counter(x['ft'] for x in d.values()))))
os.makedirs('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p1', exist_ok=True)
open('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p1/p1_table.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
