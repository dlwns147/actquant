"""chk70t.py: checks of mix70t.py. tokens of the runs of run194c70t.sh against each other; 'must' = bit equality is required. Beside it the size of the injected error by mode (it depends on the inputs, so only near-equal once the texts part)"""
import json, os, numpy as np
A = '/SSD/actquant_rloop' if os.path.exists('/SSD/actquant_rloop') else '/data-store1/leesangjun/SSD/SJ/actquant_rloop'; D = A + '/E-0191/out/f/t70t_c'; bad = 0
rd = lambda n: {r['group']: r['gen'] for r in map(json.loads, open(D + n + '.jsonl'))}
for a, b, must in (('p', 'bN', 1), ('p1', 'bN', 1), ('zs', 'bA', 1), ('m1', 'p', 1), ('m0', 'zs', 1), ('r1', 'r', 1), ('m2', 'r', 1), ('z', 'bA', 0), ('r', 'bN', 0), ('r', 'bA', 0), ('r8', 'r', 0)):
    if not all(os.path.exists(D + x + '.jsonl') for x in (a, b)): print(a, b, 'not in'); bad += must; continue
    X, Y = rd(a), rd(b); f = [next((i for i, (p, q) in enumerate(zip(X[k], Y[k])) if p != q), None if len(X[k]) == len(Y[k]) else min(len(X[k]), len(Y[k]))) for k in sorted(X)] if set(X) == set(Y) else ['other rows']; eq = len(X) == 8 and all(i is None for i in f); bad += must and not eq
    print(f"{a} = {b}: {eq}{'' if eq or not must else '   <-- MUST BE EQUAL'}; first differing token by row {f}")
for x in ('zs', 'm0', 'mx'):
    f = A + f'/E-0191/logs/f_t70t_c{x}.log'
    if os.path.exists(f): [print(x, '|', l.strip()[:400]) for l in open(f) if 'shadow:' in l]
for x in ('p', 'z', 'r', 'r8'):
    if os.path.exists(D + x + '.jsonl.res.npz'): z = np.load(D + x + '.jsonl.res.npz'); s, n = z['st'], list(z['names']); w = np.maximum(s[..., 0], 1); print(x, 'median over row-heads: |R_t| / |M_t| %.4f, |D| / |M_t| %.4f' % tuple(np.median((s[..., n.index(k)] / w)[s[..., 0] > 0]) for k in ('R_over_M', 'D_over_M')))
print('CHECKS PASS' if not bad else f'{bad} REQUIRED CHECKS FAIL OR ARE MISSING')
