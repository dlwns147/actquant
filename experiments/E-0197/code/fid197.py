"""fid197.py: partner p1's condition for the enforced verdict. Last 128 steps before token 7,392, same text: entropy and p(</think>) in the forced run against the natural run, by arm. An arm is FAITHFUL when every text repeats bit for bit, or its mean entropy change has 0 inside its interval and differs from no other arm's beyond the interval"""
import json, glob, os, numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; T0 = 7392; rng = np.random.default_rng(0); nat = {}; V = {}
for a in ('AL', 'PF', 'PE', 'QL', 'QF', 'HP'):
    v = []
    for f in sorted(glob.glob(A + f'E-0197/out/f_{a}_[0-9].jsonl')):
        for r in map(json.loads, open(f)):
            if '#pad' in r['rid']: continue
            s = r['meta']['src']
            if s not in nat: nat.clear(); nat[s] = {y['group']: (y['gen'], y['st'], len(y['gen']) - len(y['st'])) for y in map(json.loads, open(A + s))}
            g, st, sf = nat[s][r['group']]; rf = len(r['gen']) - len(r['st'])      # partner p2: position of the first recorded step; a run from the start records none for token 0
            b = np.array(r['st'][T0 - 128 - rf:T0 - rf]); c = np.array(st[T0 - 128 - sf:T0 - sf]); assert rf <= T0 - 128 and b.shape == c.shape == (128, 5) and g[:T0] == r['gen'][:T0]
            v.append([(b[:, 3] - c[:, 3]).mean(), np.abs(b[:, 3] - c[:, 3]).mean(), 100 * (np.exp(b[:, 1]) - np.exp(c[:, 1])).sum(), (b == c).all()])
    if v: V[a] = v = np.array(v); q = np.percentile(v[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5], 0); print(a, 'texts', len(v), 'equal in every step %d' % v[:, 3].sum(), '| entropy change %+.4f [%+.4f, %+.4f], size %.4f | summed chance of </think> x 100 %+.2f [%+.2f, %+.2f]' % (v[:, 0].mean(), *q[:, 0], v[:, 1].mean(), v[:, 2].mean(), *q[:, 2]))
print('END')
