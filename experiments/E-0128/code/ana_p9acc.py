"""E-0128 p9 (c) accuracy of the 3 matched-memory pairs (fresh120 x seeds 0,1, uncapped, cap 16384). usage: python3 code/ana_p9acc.py <acc dir> <out.md>
paired difference over items (the two seeds of an item averaged first: n = 120 items), SE = std / sqrt(n)."""
import json, sys, os
import numpy as np
d = sys.argv[1]; A = {}
for t in ('S_M40', 'ST_K4_u2', 'S_M60', 'ST_K4_u4', 'S_M90', 'GGA_K3_S20'):
    f = f'{d}/pu_{t}.jsonl'
    if os.path.exists(f):
        rows = [json.loads(l) for l in open(f)]; by = {}
        for r in rows: by.setdefault(r['id'], []).append(r)
        A[t] = by
PAIRS = [('S_M40', 'ST_K4_u2', 'L = 2K, M = 40 MB', 6.155), ('S_M60', 'ST_K4_u4', 'L = 4K, M = 60 MB', 0.573), ('S_M90', 'GGA_K3_S20', 'L = 8K, M = 90 MB', 0.140)]
out = ['| pair (matched at L) | schedule | acc % | fixed split | acc % | gap (sched - fixed) pt ± paired SE (items, n) | JSD-gap at L (x1e-3) | gen hit cap sched / fixed (of 240) | mean n_gen sched / fixed |', '|---|---|---|---|---|---|---|---|---|']
for a, b, lab, jg in PAIRS:
    if a not in A or b not in A: out.append(f'| {lab} | {a} | (missing) | {b} | (missing) | | | | |'); continue
    ids = sorted(set(A[a]) & set(A[b]))
    va = np.array([np.mean([r['value'] for r in A[a][i]]) for i in ids]) * 100; vb = np.array([np.mean([r['value'] for r in A[b][i]]) for i in ids]) * 100; dd = va - vb
    ca = sum(bool(r['hit_cap']) for i in ids for r in A[a][i]); cb = sum(bool(r['hit_cap']) for i in ids for r in A[b][i])
    na = np.mean([r['n_gen'] for i in ids for r in A[a][i]]); nb = np.mean([r['n_gen'] for i in ids for r in A[b][i]])
    se = lambda x: x.std(ddof=1) / len(x) ** .5
    seeds = lambda t: sorted({r['k'] for i in ids for r in A[t][i]})
    out.append(f'| {lab} | {a} | {va.mean():.1f} ± {se(va):.1f} | {b} | {vb.mean():.1f} ± {se(vb):.1f} | {dd.mean():+.1f} ± {se(dd):.1f} (n={len(ids)}, seeds {seeds(a)}/{seeds(b)}) | {jg:+.3f} | {ca} / {cb} | {na:.0f} / {nb:.0f} |')
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
