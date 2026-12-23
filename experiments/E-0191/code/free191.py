"""free191.py: EXPLORATORY. What do free off-benchmark generations look like per plan (E-0190 out/d)? cue rate, literal repetition, novelty over time. numpy, CPU node"""
import json, numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; S = json.load(open(A + 'E-0191/specs/sets.json')); C = np.array(S['C']); TE = 248069; o = {}
def rep(g, n):
    if len(g) < n + 1: return np.zeros(len(g), bool)
    h = np.zeros(len(g) - n + 1, np.uint64)
    for i in range(n): h = h * np.uint64(1000003) + g[i:len(g) - n + 1 + i].astype(np.uint64)
    _, first = np.unique(h, return_index=True); r = np.ones(len(h), bool); r[first] = False; return r
B = ((0, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384)); V = {}
for a in ('RSR', 'HG7', 'EE', 'DBR', 'W5E', 'W5S'):
    for k in (0, 1):
        try: L = open(A + f'E-0190/out/d/{a}_{k}.jsonl')
        except FileNotFoundError: continue
        for x in map(json.loads, L):
            g = np.array(x['gen']); e = int(np.nonzero(g == TE)[0][0]) if (g == TE).any() else len(g); g = g[:e]; r8, r30 = rep(g, 8), rep(g, 30); c = np.isin(g, C)
            V.setdefault(a, []).append((x['meta']['kind'], (x['gen'][-1] if x['stopped'] else -1) >= 0, e, [(max(0, min(hi, e) - lo), r8[lo:hi].sum(), r30[lo:hi].sum(), c[lo:hi].sum()) for lo, hi in B], r30[-2000:].mean() if len(r30) else 0))
for a, v in V.items():
    for kind in ('math', 'struct'):
        w = [x for x in v if x[0] == kind]; q = np.array([x[3] for x in w], float).sum(0); un = [x for x in w if not x[1]]
        print(a, kind, 'n', len(w), 'unfinished %.1f' % (100 * len(un) / len(w)), 'looping at the end among unfinished %d' % sum(x[4] > .5 for x in un), '| per window share of 8-gram repeats', (q[:, 1] / q[:, 0]).round(3).tolist(), '30-gram', (q[:, 2] / q[:, 0]).round(3).tolist(), 'cues/1000', (1e3 * q[:, 3] / q[:, 0]).round(1).tolist())
