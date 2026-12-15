"""E-0128 p10 accuracy: J vs best fixed competitor at 4 (M, L) points (fresh120 x seeds 0,1, uncapped, cap 16384). usage: python3 code/ana_p10acc.py <acc dir> <out.md>
paired difference over items (two seeds of an item averaged first, n = 120), SE = std / sqrt(n). 'pred' = JSD gap at L from ana10 (comparator - J, x1e-3; positive = J better)."""
import json, sys, os
import numpy as np
d = sys.argv[1]; A = {}
for t in ('A_J', 'A_C', 'B_J', 'B_C', 'C_J', 'C_C', 'D_J', 'D_C'):
    f = f'{d}/pu_{t}.jsonl'
    if os.path.exists(f):
        by = {}
        for l in open(f): r = json.loads(l); by.setdefault(r['id'], []).append(r)
        A[t] = by
P = [('A', 'L = 8K, M = 80 MB', 'JS15 @cap96 (68 MB at 8K)', 'PK + GGA+PW-rule G20 state @cap96 (73 MB)', +0.169), ('B', 'L = 8K, M = 96 MB', 'JS9 @cap160 (95 MB)', 'PK + GGA+PW-rule G9 state @cap160 (95 MB)', +0.038),
     ('C', 'L = 2K, M = 48 MB', 'JS15 @cap64 (48 MB)', 'state-only u8 (K4, 47 MB)', +0.059), ('D', 'L = 2K, M = 40 MB', 'JS9 @cap40 (33 MB)', 'static joint ST9A_L2K_M40 (40 MB)', -0.241)]
out = ['| point | J | acc % | competitor | acc % | gap (J - comp) pt ± paired SE | pred JSD gap (x1e-3) | gen hit cap J / comp (of 240) | mean n_gen J / comp |', '|---|---|---|---|---|---|---|---|---|']
se = lambda x: x.std(ddof=1) / len(x) ** .5
for k, lab, jn, cn, pg in P:
    a, b = k + '_J', k + '_C'
    if a not in A or b not in A: out.append(f'| {lab} | {jn} | (missing) | {cn} | (missing) | | | | |'); continue
    ids = sorted(set(A[a]) & set(A[b]))
    va = np.array([np.mean([r['value'] for r in A[a][i]]) for i in ids]) * 100; vb = np.array([np.mean([r['value'] for r in A[b][i]]) for i in ids]) * 100; dd = va - vb
    ca = sum(bool(r['hit_cap']) for i in ids for r in A[a][i]); cb = sum(bool(r['hit_cap']) for i in ids for r in A[b][i])
    na = np.mean([r['n_gen'] for i in ids for r in A[a][i]]); nb = np.mean([r['n_gen'] for i in ids for r in A[b][i]])
    out.append(f'| {lab} | {jn} | {va.mean():.1f} ± {se(va):.1f} | {cn} | {vb.mean():.1f} ± {se(vb):.1f} | {dd.mean():+.1f} ± {se(dd):.1f} (n={len(ids)}) | {pg:+.3f} | {ca} / {cb} | {na:.0f} / {nb:.0f} |')
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
