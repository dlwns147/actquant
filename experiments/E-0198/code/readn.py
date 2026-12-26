"""readn.py (host): step 1d, frozen 2026-12-26 before any grade of N4: KV 4 bit throughout (N4a, N4b = seeds of AL, QL) - lowered when full (AL, QL), right by 8,192, natural, mean of the two seeds inside an item, 10,000 bootstrap draws over items.
MAIN = 155 items the uncompressed original has answered by 8,192 in both runs. ROOM: >= 3 with the interval above 0; NO ROOM: upper end < 3; else OPEN. Beside it, no verdict: 90 items (8,192 to 16,384), all 245, tasks, each seed; static prefix (PF, QF) on the same items; share finished"""
import json, os, glob, numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; W = A + 'E-0197/out/results/'; O = A + 'E-0194/b/results/'; N = A + 'E-0198/out/results/'; TE = 248069; rg = np.random.default_rng(0)
I = sorted((x['meta']['task'], x['group']) for f in glob.glob(A + 'E-0198/specs/N4a_?.json') for x in json.load(open(f))['rows']); assert len(I) == 245; V = {}
for a in ('AL', 'PF', 'QL', 'QF', 'N4a', 'N4b'):
    y = {}
    for t in ('math', 'zebra'):
        for e in ('', '_e35'):
            f = (O + f'pu_d15AL_{t}{e}.jsonl') if a == 'AL' else ((N if a[0] == 'N' else W) + f'pu_{a}_{t}{e}.jsonl')
            if os.path.exists(f): y |= {(t, u['id']): (100. * (u['value'] > 0 and u['n_gen'] <= 8192 and not u['hit_cap']), 100. * (u['n_gen'] <= 8192 and not u['hit_cap'])) for u in map(json.loads, open(f))}
    V[a] = np.array([y[k] for k in I])
L = []
for i in (1, 2): L.append({r['group']: len(r['gen']) if r['stopped'] and TE in r['gen'] else 10 ** 6 for r in map(json.loads, open(A + f'E-0194/b/ref130_{i}.jsonl'))})
b = np.array([max(L[0][k[1]], L[1][k[1]]) for k in I]); z = np.array([k[0] == 'zebra' for k in I]); assert (b <= 8192).sum() == 155 and b.max() <= 16384
def ci(d): m = d[rg.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.percentile(m, (2.5, 97.5))
q = lambda t: '%+.1f [%.1f, %.1f]' % tuple(t); M = lambda a, c: (V[a[0]][:, c] + V[a[1]][:, c]) / 2; n4, al, pf = (M(p, 0) for p in (('N4a', 'N4b'), ('AL', 'QL'), ('PF', 'QF'))); fn, fa = M(('N4a', 'N4b'), 1), M(('AL', 'QL'), 1); m = b <= 8192
for n, j in (('MAIN: original has answered by 8,192', m), ('8,192-16,384', ~m), ('all 245', m | ~m), ('MAIN puzzles', m & z), ('MAIN maths', m & ~z)):
    x = ci((n4 - al)[j]); print('##', n, j.sum(), '| right: 4 bit %.1f, lowered when full %.1f, static prefix %.1f' % (n4[j].mean(), al[j].mean(), pf[j].mean()), '| 4 bit - lowered', q(x), '| 4 bit - prefix', q(ci((n4 - pf)[j])), '| finished %.1f / %.1f' % (fn[j].mean(), fa[j].mean()))
    if n[:5] == 'MAIN:': print('READING:', 'ROOM' if x[0] >= 3 and x[1] > 0 else 'NO ROOM' if x[2] < 3 else 'OPEN', '| seed 1', q(ci((V['N4a'] - V['AL'])[j, 0])), 'seed 2', q(ci((V['N4b'] - V['QL'])[j, 0])))
print('END')
