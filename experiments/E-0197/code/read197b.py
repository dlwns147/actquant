"""read197b.py (host): AL - PF on two seeds (AL, PF; QL, QF), frozen before the second seed ran. Right by 8,192, mean of the two seeds inside an item, 10,000 bootstrap draws over items; same verdict words as read197.py. Second reading: puzzles and maths apart, each seed alone"""
import json, os, glob, numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; W = A + 'E-0197/out/results/'; O = A + 'E-0194/b/results/'; rg = np.random.default_rng(0); V = {}
I = sorted((x['meta']['task'], x['group']) for f in glob.glob(A + 'E-0197/specs/PF_0?.json') for x in json.load(open(f))['rows']); assert len(I) == 410; ix = rg.integers(0, 410, (10000, 410))
for a in ('AL', 'PF', 'QL', 'QF'):
    F = json.load(open(W + f'forced_{a}.json'))['forced'][a]; y = {}
    for t in ('math', 'zebra'):
        for e in ('', '_e35'):
            f = (O + f'pu_d15AL_{t}{e}.jsonl') if a == 'AL' else (W + f'pu_{a}_{t}{e}.jsonl')
            if os.path.exists(f): y |= {(t, u['id']): 100. * (u['value'] > 0 and u['n_gen'] <= 8192 and not u['hit_cap']) for u in map(json.loads, open(f))}
    V[a] = np.array([[y[k], F.get(k[0] + '|' + k[1], y[k])] for k in I]); print(a, 'natural %.1f enforced %.1f forced %d' % (*V[a].mean(0), len(F)))
def ci(d): m = d[rg.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.percentile(m, (2.5, 97.5))
q = lambda t: '%+.1f [%.1f, %.1f]' % tuple(t); z = np.array([k[0] == 'zebra' for k in I]); d1, d2 = V['AL'] - V['PF'], V['QL'] - V['QF']; d = (d1 + d2) / 2
for n, x in (('two seeds', d), ('seed 1', d1), ('seed 2', d2), ('puzzles', d[z]), ('maths', d[~z])): print(f'AL - PF {n}: natural {q(ci(x[:, 0]))} | enforced {q(ci(x[:, 1]))}')
for c, n in ((1, 'enforced'), (0, 'natural')): m, lo, hi = ci(d[:, c]); print('VERDICT' if c else 'beside it,', n + ':', 'DYNAMIC BEATS THE STATIC PREFIX' if m >= 3 and lo > 0 else 'NOT SHOWN (3 points ruled out)' if hi < 3 else 'OPEN')
print('END')
