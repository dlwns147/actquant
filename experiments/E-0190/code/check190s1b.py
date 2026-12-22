"""check190s1b.py BSMOKE.jsonl INF.jsonl: pass criteria of the BDR smoke (rows HX / BDR of 2 items; second file = the same spec with eps_B = inf)"""
import json, sys
import numpy as np
L = lambda f: {(r['group'], r['meta']['arm']): r for r in map(json.loads, open(f))}; A, Z = map(L, sys.argv[1:3]); I = sorted({k[0] for k in A}); bad = 0
def ck(c, m):
    global bad; print(('ok   ' if c else 'FAIL ') + m); bad += not c
ck(len(A) == len(Z) == 4 and len(I) == 2, f'{len(A)} + {len(Z)} rows, {len(I)} items')
for i in I:
    h, r, z, hz = A[i, 'HX'], A[i, 'BDR'], Z[i, 'BDR'], Z[i, 'HX']; t = h['t_b']; k = t - h['stat_from'] + 1
    ck(r['gen'][:t] == h['gen'][:t] and r['st'][:k] == h['st'][:k], f'{i} BDR: forced text and every statistic up to the first BDR write == HX ({k} steps)'); ck(r['st'][k:] != h['st'][k:], f'{i} BDR: statistics differ from HX afterwards')
    ck(z['gen'] == hz['gen'] and z['st'] == hz['st'], f'{i} BDR at eps_B = inf == HX of the same batch: {len(z["gen"]) - t} new tokens and all statistics'); ck(h['gen'] == hz['gen'] and h['st'] == hz['st'], f'{i}: the HX row does not depend on the rows beside it')
for f, e, lo, hi in ((sys.argv[1], 0.2, 0.005, 0.12), (sys.argv[2], np.inf, 0.0, 0.0)):
    q = np.load(f + '.rsr.npz'); c = q['st'][..., 0].sum((1, 2)) / (q['writes'] * q['st'].shape[1] * q['st'].shape[2]); ck(float(q['eps']) == e and bool((c >= lo).all() and (c <= hi).all()), f'eps_B {float(q["eps"]):g}: codes switched {c.round(4).tolist()} (offline at 0.2: 0.031), error energy x {(q["st"][..., 2].sum((1, 2)) / q["st"][..., 1].sum((1, 2))).round(3).tolist()} (offline 1.14)')
print('SMOKE PASS' if not bad else f'SMOKE: {bad} FAILED'); sys.exit(bad > 0)
