"""E-0128 p30: JG82/JG93/DG93 hybrid at 82/93 budgets; (from p27) DG82/JG72 (gradient costs pooled to 96 groups) vs D82/J72 (per-head gradient) vs DW82/JW72 (JSD, 96 groups). Seed-mean per item (seeds 0-3 = tag + tag r), 120 items, paired SE over items. usage (cwd E-0128): python3 code/ana_p27.py <acc12 dir> <out.md>"""
import json, sys, numpy as np
d, outf = sys.argv[1:3]
def load(t):
    by = {}
    for s in ('', 'r'):
        for l in open(f'{d}/pu_{t}{s}.jsonl'): r = json.loads(l); by.setdefault(r['id'], []).append(r['value'])
    assert len(by) == 120 and all(len(v) == 4 for v in by.values()), (t, len(by), sorted({len(v) for v in by.values()}))
    ids = sorted(by); return np.array([np.mean(by[i]) for i in ids]) * 100, ids
A = {t: load(t) for t in ('G82','G93','JW82','JG82','DG82','JW93','JG93','D93','DG93')}
assert len({tuple(v[1]) for v in A.values()}) == 1
se = lambda x: x.std(ddof=1) / len(x) ** .5
out = ['| arm | state costs / units | acc % ± SE (120 items, seeds 0-3) |', '|---|---|---|']
dsc = {'G82': 'GGA+PW, K3 (budget 82)', 'G93': 'GGA+PW, K3 (budget 93)', 'JW82': 'JSD joint, 96 groups', 'JG82': 'JW82 KV + pooled-gradient state', 'DG82': 'K3 + pooled-gradient state', 'JW93': 'JSD joint, 96 groups', 'JG93': 'JW93 KV + pooled-gradient state', 'D93': 'K3 + gradient 768 heads', 'DG93': 'K3 + pooled-gradient state'}
for t in dsc: v = A[t][0]; out.append(f'| {t} | {dsc[t]} | {v.mean():.1f} ± {se(v):.1f} |')
out += ['', '| difference | pt ± paired SE | z |', '|---|---|---|']
for a, b in (('JG82','JW82'),('JG82','DG82'),('JG93','JW93'),('DG93','D93'),('DG93','JG93'),('JG82','G82'),('JG93','G93'),('DG82','G82'),('DG93','G93'),('JW82','G82'),('JW93','G93'),('D93','G93')):
    x = A[a][0] - A[b][0]; out.append(f'| {a} − {b} | {x.mean():+.1f} ± {se(x):.1f} | {x.mean() / se(x):+.1f} |')
open(outf, 'w').write('\n'.join(out)); print('\n'.join(out))
