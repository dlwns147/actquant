"""E-0178 PoC compare: scored rows (score177 format) -> per arm accuracy, cap rate, paired difference vs hx with 95% bootstrap CI (items, 10k). usage: cmppoc178.py scored.jsonl"""
import json, sys, numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]; A = {}
for r in rows: A.setdefault(r['arm'], {})[r['id']] = (r['value'], r['hit_cap'])
hx = A['hx']; rng = np.random.default_rng(0)
for a, d in A.items():
    ids = sorted(set(d) & set(hx)); v = np.array([d[i][0] for i in ids]); c = np.mean([d[i][1] for i in ids])
    line = f'{a}: n {len(ids)} acc {100*v.mean():.1f} cap {100*c:.1f}'
    if a != 'hx':
        dv = v - np.array([hx[i][0] for i in ids]); bs = [dv[rng.integers(0, len(dv), len(dv))].mean() for _ in range(10000)]
        line += f' | vs hx {100*dv.mean():+.1f} pp [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]'
    print(line)
