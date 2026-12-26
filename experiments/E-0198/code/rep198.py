"""rep198.py (host, POST HOC, no GPU; partner p10): is the delay of KV 3 bit against 4 bit repeated text or new text? Thinking tokens before HL's first lowering (all blocks 3 bit in H3). A token is 'repeated' if the 32-token span that ends in it has occurred before in the same text (also 16). Paired H3 - H4, item means over two seeds, 10,000 draws over 183 items"""
import json, numpy as np, mk198 as K, mk198h as Z, mk198x as X
from collections import defaultdict
I = Z.items(); g = {x['group']: i for i, x in enumerate(I)}; fl = np.array([X.first(len(x['prompt_ids'])) for x in I]); z = np.array([x['meta']['task'] == 'zebra' for x in I]); rg = np.random.default_rng(0)
def rep(h, w):
    s = set(); n = 0; B = 1000003; M = (1 << 61) - 1; v = 0; P = pow(B, w, M)
    for i, t in enumerate(h):
        v = (v * B + t + 1) % M
        if i >= w: v = (v - (h[i - w] + 1) * P) % M
        if i >= w - 1: n += v in s; s.add(v)
    return n
A = {}
for a in ('H3', 'H4'):
    u = np.zeros((len(I), 2, 4))
    for k in range(8):
        for r in map(json.loads, open(K.O + f'{a}_{k}.jsonl')):
            i, s, h = g[r['group']], r['meta']['s'], r['gen']; e = K.TE in h; h = h[:h.index(K.TE)] if e else h; h = h[:fl[i] - 1]; u[i, s] = len(h), rep(h, 32), rep(h, 16), e and len(h) < fl[i] - 1
    A[a] = u
ci = lambda d: '%+.0f [%+.0f, %+.0f]' % (d.mean(), *np.percentile(d[rg.integers(0, len(d), (10000, len(d)))].mean(1), (2.5, 97.5)))
D = (A['H3'] - A['H4']).mean(1)
for nm, j in (('all', z | ~z), ('puzzles', z), ('maths', ~z)):
    print(nm, j.sum(), '| thinking tokens before the lowering 3 bit %.0f 4 bit %.0f, diff' % (A['H3'][j, :, 0].mean(), A['H4'][j, :, 0].mean()), ci(D[j, 0]), '| repeated (span 32) %.0f / %.0f, diff' % (A['H3'][j, :, 1].mean(), A['H4'][j, :, 1].mean()), ci(D[j, 1]), '| (span 16) %.0f / %.0f' % (A['H3'][j, :, 2].mean(), A['H4'][j, :, 2].mean()), ci(D[j, 2]), '| new (32)', ci(D[j, 0] - D[j, 1]))
