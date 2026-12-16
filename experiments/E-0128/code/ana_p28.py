"""E-0128 p28: GJ (one gradient score for KV + state, joint DP, alpha=1) vs existing arms. Seed-mean per item (seeds 0-3 = tag + tag r), 120 items, paired SE over items. usage (cwd E-0128): python3 code/ana_p28.py <acc12 dir> <out.md>"""
import json, sys, os, numpy as np
d, outf = sys.argv[1:3]
def load(t):
    by = {}
    for s in ('', 'r'):
        f = f'{d}/pu_{t}{s}.jsonl'
        if not os.path.exists(f): return None
        for l in open(f): r = json.loads(l); by.setdefault(r['id'], []).append(r['value'])
    nseed = {len(v) for v in by.values()}
    assert len(by) == 120 and nseed == {4}, (t, len(by), nseed)
    ids = sorted(by); return np.array([np.mean(by[i]) for i in ids]) * 100
se = lambda x: x.std(ddof=1) / len(x) ** .5
CMP = {72: ['JG72', 'JW72', 'J72', 'D72'], 82: ['DG82', 'JW82', 'J82', 'D82', 'G82'], 93: ['JW93', 'J93', 'D93', 'G93']}
out = ['| arm | acc % ± SE (120 items, seeds 0-3) |', '|---|---|']; A = {}
for B in CMP:
    for t in ['GJ%d' % B] + CMP[B]:
        if t not in A: A[t] = load(t)
        if A[t] is not None: out.append(f'| {t} | {A[t].mean():.1f} ± {se(A[t]):.1f} |')
        else: out.append(f'| {t} | (not finished) |')
out += ['', '| budget | difference | pt ± paired SE | z |', '|---|---|---|---|']
for B in CMP:
    g = A['GJ%d' % B]
    if g is None: continue
    for t in CMP[B]:
        if A[t] is None: continue
        x = g - A[t]; out.append(f'| {B} | GJ{B} − {t} | {x.mean():+.1f} ± {se(x):.1f} | {x.mean() / se(x):+.1f} |')
open(outf, 'w').write('\n'.join(out)); print('\n'.join(out))
