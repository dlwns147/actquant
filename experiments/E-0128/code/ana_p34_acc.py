"""E-0128 p34 step 4: DW16_82 vs DG82 / DW82 on p12 items, seed-mean per item (seeds 0-3 = tag + tag r), paired SE over items; cap hits, n_gen. usage: ana_p34_acc.py <acc12 dir> <out.md>"""
import json, sys, numpy as np
d, outf = sys.argv[1:3]
def load(t):
    by = {}; ng = {}; cp = {}
    for s in ('', 'r'):
        for l in open(f'{d}/pu_{t}{s}.jsonl'): r = json.loads(l); by.setdefault(r['id'], []).append(r['value'])
        for l in open(f'{d}/{t}{s}_pm.jsonl'): r = json.loads(l); ng.setdefault(r['id'], []).append(r['n_gen']); cp.setdefault(r['id'], []).append(float(r['hit_cap']))
    assert len(by) == 120 and all(len(v) == 4 for v in by.values()), (t, len(by), sorted({len(v) for v in by.values()}))
    ids = sorted(by); f = lambda D: np.array([np.mean(D[i]) for i in ids])
    return f(by) * 100, f(ng), f(cp) * 100, ids
T = ('DW16', 'DG82', 'DW82'); A = {t: load(t) for t in T}; assert len({tuple(v[3]) for v in A.values()}) == 1
se = lambda x: x.std(ddof=1) / len(x) ** .5
out = ['| arm | acc % ± SE (120 items, seeds 0-3) | cap-hit % ± SE | mean n_gen ± SE |', '|---|---|---|---|']
for t in T: out.append(f'| {t} | {A[t][0].mean():.1f} ± {se(A[t][0]):.1f} | {A[t][2].mean():.1f} ± {se(A[t][2]):.1f} | {A[t][1].mean():.0f} ± {se(A[t][1]):.0f} |')
out += ['', '| paired difference | acc pt ± SE | z | cap-hit pt ± SE | n_gen ± SE |', '|---|---|---|---|---|']
for a, b in (('DW16', 'DG82'), ('DW16', 'DW82'), ('DG82', 'DW82')):
    x = A[a][0] - A[b][0]; c = A[a][2] - A[b][2]; n = A[a][1] - A[b][1]
    out.append(f'| {a} − {b} | {x.mean():+.1f} ± {se(x):.1f} | {x.mean() / se(x):+.1f} | {c.mean():+.1f} ± {se(c):.1f} | {n.mean():+.0f} ± {se(n):.0f} |')
open(outf, 'w').write('\n'.join(out)); print('\n'.join(out))
