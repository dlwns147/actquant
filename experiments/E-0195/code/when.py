"""E-0195 step 3, no new run: WHEN does an arm's loss of endings arise? Life table on thinking length: of the texts still thinking at a, the share ended by b (prompt + output tokens). Arms run from the first token. usage: when.py QTOPICS_OUT OUT"""
import json, sys, glob, numpy as np
O, D = sys.argv[1:3]; TE = 248069; C = 32768; BL = {'mt63_138', 'mt63_226'}; L = {}
rows = lambda d, p: (json.loads(l) for f in sorted(glob.glob(f'{d}/{p}.jsonl')) for l in open(f))
for a, s, d, p in (('4 bit', 1, O, 'kn_c?'), ('4 bit', 2, O, 'kk_e?'), ('KV2', 1, O, 'kn_1?'), ('KV2', 2, O, 'kn_3?'), ('static S', 0, O, 'dy_es?'), ('P185', 0, D, 'p185_?'), ('P159', 0, D, 'p159_?')):
    for r in rows(d, p):
        m = r['meta']
        if m['task'] == 'math5' and m['unit'] not in BL: g = r['gen'][:C]; L.setdefault(a, {})[s or m['seed_no'], m['unit']] = m['L'] + g.index(TE) if TE in g else 10 ** 6
U = sorted({k[1] for k in L['4 bit']}); ix = np.random.default_rng(0).integers(0, len(U), (4000, len(U))); E = [(0, 4864), (4864, 9216), (9216, 17664), (17664, 25000), (25000, 34000)]
V = {a: np.array([[v[s, u] for s in (1, 2)] for u in U]) for a, v in L.items() if len(v) == 256}
print('arms', {a: len(v) for a, v in L.items()})
def h(v, a, b, I=None): v = v if I is None else v[I]; ax = (-2, -1); return 100 * ((v >= a) & (v < b)).sum(ax) / np.maximum(1, (v >= a).sum(ax))
for a, b in E:
    r = V['4 bit']; print(f'\nstill thinking at {a:6d}, ended by {b}: 4 bit {h(r, a, b):.1f} % of {(r >= a).sum()}')
    for n, v in V.items():
        if n == '4 bit': continue
        d = h(v, a, b, ix) - h(r, a, b, ix); print(f'   {n:9s} {h(v, a, b):5.1f} % of {(v >= a).sum():3d}   minus 4 bit {h(v, a, b) - h(r, a, b):+.1f} [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]')
print('\nWHEN END')
