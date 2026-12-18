"""E-0144: per layer band, cost(arm) / cost(clean) on the same draw, per head; spread and width-to-width shape. CPU. usage: ratio144.py <cal dir> <out.json>"""
import sys, json, os
import numpy as np, torch
cal, out = sys.argv[1], sys.argv[2]
lay = np.repeat(np.arange(24), 32); bands = {'0-5': (0, 6), '6-11': (6, 12), '12-17': (12, 18), '18-23': (18, 24)}
load = lambda t: torch.load(f'{cal}/{t}.pt', map_location='cpu', weights_only=False)
C = {t: load(t)['cost'].double().numpy() for t in ('clean_s0', 'clean_s1', 'k3_s0', 'k3_s1', 'pw_s0') if os.path.exists(f'{cal}/{t}.pt')}
res = {}
for x, y in (('k3_s0', 'clean_s0'), ('k3_s1', 'clean_s1'), ('pw_s0', 'clean_s0'), ('clean_s1', 'clean_s0')):
    if x not in C: continue
    r = {}
    for col, w in enumerate((2, 3, 4, 6, 8)):
        q = C[x][:, col] / C[y][:, col]
        r[f'w{w}'] = {b: dict(median=float(np.median(q[(lay >= lo) & (lay < hi)])), p25=float(np.percentile(q[(lay >= lo) & (lay < hi)], 25)),
                               p75=float(np.percentile(q[(lay >= lo) & (lay < hi)], 75)), sum_ratio=float(C[x][(lay >= lo) & (lay < hi), col].sum() / C[y][(lay >= lo) & (lay < hi), col].sum()))
                      for b, (lo, hi) in bands.items()}
    res[f'{x} / {y}'] = r
res['nll'] = {t: float(np.mean(load(t)['loss'])) for t in C}
json.dump(res, open(out, 'w'), indent=1)
for k, r in res.items():
    if k == 'nll': print(k, r); continue
    for w in ('w2', 'w4'):
        print(k, w, {b: f"med {v['median']:.3f} [{v['p25']:.3f},{v['p75']:.3f}] sum {v['sum_ratio']:.3f}" for b, v in r[w].items()})
