"""regrade198.py (host, post hoc 12-27, no GPU): this track's accuracy contrasts with ENDED maths graded by VALUE (lead's E-0194/code/regrade153.py, unchanged, all arms alike) beside the frozen string grade. N16 uses the 24,576-token files (pu24_). 95 % item bootstrap"""
import sys, os, json, random, numpy as np
sys.path.insert(0, '../../E-0194/code'); import regrade153 as G
B = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; left = {}
def load(a):
    d, a = a.split('/'); R = B + {'b': 'E-0194/b', 'o': 'E-0198/out'}[d] + '/results/'; o = {}
    for t in ('math', 'zebra'):
        f = R + f'pu24_{a}_{t}.jsonl'; f = f if os.path.exists(f) else R + f'pu_{a}_{t}.jsonl'
        W = {x['id']: x for x in map(json.loads, open(R + f'rows_{a}_{t}.jsonl'))} if t == 'math' else {}
        for p in map(json.loads, open(f)):
            v = w = float(p['value'] > 0 and not p['hit_cap'])
            if t == 'math' and not p['hit_cap'] and not v:
                g = G.box(W[p['id']]['text'].split('</think>')[-1])
                if g is not None and G.same(W[p['id']]['gold'], g): w = 1.
                else: left[a, p['id']] = (W[p['id']]['gold'][:50], (g or 'NO BOX')[:50])
            o[p['id']] = (v, w, t)
    return o
def arm(s): return {(k if '#' in k else f'{k}#{i}'): v for i, a in enumerate(s.split('+')) for k, v in load(a).items()}
for c in sys.argv[1:]:
    x, y = c.split(':'); P, Q = arm(x), arm(y); assert sorted(P) == sorted(Q), (c, len(P), len(Q)); I = sorted({k.split('#')[0] for k in P}); K = {i: [k for k in P if k.split('#')[0] == i] for i in I}; r = np.random.default_rng(0)
    for T in (None, 'math'):
        J = [i for i in I if T in (None, P[K[i][0]][2])]; o = []
        for j in (0, 1):
            m = lambda D: 100 * np.mean([np.mean([D[k][j] for k in K[i]]) for i in J]); s = np.array([np.mean([P[k][j] - Q[k][j] for k in K[i]]) for i in J]); q = np.percentile(100 * s[r.integers(0, len(J), (10000, len(J)))].mean(1), (2.5, 97.5)); o.append('%.1f / %.1f %+.1f [%.1f, %.1f]' % (m(P), m(Q), 100 * s.mean(), *q))
        print(c, T or 'all', len(J), '| as graded', o[0], '| by value', o[1])
print('still wrong, ended:', len(left)); [print('  ', *k, v) for k, v in sorted(left.items())]
