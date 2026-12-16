"""E-0128 p36: ceiling (fp32 state) minus anchor (quantized state), paired over items. usage (cwd results/p36): python3 ../../code/ana_p36.py <out.md> A:a,ar B:b,br ...  e.g. C82=F3,F3r DG82=DG82,DG82r"""
import json, sys, numpy as np
out = sys.argv[1]; arms = dict(a.split('=') for a in sys.argv[2:] if '=' in a); pairs = [a for a in sys.argv[2:] if ':' in a]
def load(files):
    by, hit = {}, []
    for f in files.split(','):
        for l in open(f'pu_{f}.jsonl'):
            r = json.loads(l); by.setdefault(r['id'], []).append(r['value']); hit.append(bool(r['hit_cap']))
    ids = sorted(by); assert len(ids) == 120 and all(len(v) == 4 for v in by.values()), (files, len(ids), {len(v) for v in by.values()})
    return ids, np.array([np.mean(by[i]) for i in ids]) * 100, float(np.mean(hit)) * 100, len(hit)
se = lambda x: x.std(ddof=1) / len(x) ** .5
A = {k: load(v) for k, v in arms.items()}
L = ['| arm | acc % ± SE (120 items, 4 seeds) | cap-hit % (rows) |', '|---|---|---|']
for k, (ids, v, h, n) in A.items(): L.append(f'| {k} | {v.mean():.1f} ± {se(v):.1f} | {h:.1f} ({n}) |')
L += ['', '| difference (ceiling − anchor) | pt ± paired SE | z |', '|---|---|---|']
for p in pairs:
    a, b = p.split(':'); assert A[a][0] == A[b][0]; x = A[a][1] - A[b][1]; L.append(f'| {a} − {b} | {x.mean():+.1f} ± {se(x):.1f} | {x.mean()/se(x):+.1f} |')
open(out, 'w').write('\n'.join(L)); print('\n'.join(L))
