"""E-0196 specs. usage mk96.py ITEMS QTOPICS_SF_SPEC OUT   -> smoke, m1_00..23 (seed 1), m2_00..23 (seed 2); all arms of a question in one set; 36 sets a seed"""
import json, sys, os, functools
src = open(os.path.dirname(os.path.abspath(__file__)) + "/drv96.py").read(); exec(src[src.index("UB = {"):src.index("def slope1f")])      # the driver's own planner
assert 4194304 + 50 * 8704 * 128 + 209 * 4675 * 128 <= 185000000 < 4194304 + 51 * 8704 * 128 + 208 * 4675 * 128
I, S, D = sys.argv[1:4]; I = json.load(open(I)); d = json.load(open(S)); plan = d['plan']; base = d['rows'][0]; C = 32768; BUD = 185000000; K4 = [[0, 16, 16], [128, 4, 4]]; PM = [[2, 2], [3, 3], [3, 3], [3, 3], [2, 2], [2, 2], [2, 2], [2, 2]]
assert [w[1][1:] for w in base['meta']['kvl']] == PM and len(I) == 512
INFO = []
@functools.lru_cache(None)
def last(L, n, bud):
    """partner p2: D's widths at the token cap, by the driver's planner. Stored blocks = whole blocks but the newest (the engine keeps 128 tokens before it writes)"""
    N = (L + n - 1) // 128 - 1; fl = [b for x in PM for b in x]; w = {0: [16] * 16}; low = None
    for o in range(128, N * 128, 128):
        w[o] = [4] * 16; J, tot = plan2(w, fl, bud); low = low or (J and o + 256)
    T = []
    for i in range(8):
        t = []
        for o in range(0, N * 128, 128): t = t if t and t[-1][1:] == w[o][2 * i:2 * i + 2] else t + [[o, *w[o][2 * i:2 * i + 2]]]
        T.append(t)
    b4 = sum(UB[4]) * 8; b2 = sum(UB[2]) * 8; b0 = sum(UB[16]) * 8; p = min(N - 1, (bud - b0 - (N - 1) * b2) // (b4 - b2)); INFO.append((N, tot, p, b0 + p * b4 + (N - 1 - p) * b2, low, sum(w[o] != fl for o in w if o))); return T, p
def row(x, a, s, i, n=C, bud=BUD):
    L = len(x['prompt_ids']); T, p = last(L, n, bud); m = dict(item=x['unit'], task='math5', unit=x['unit'], gold=x['gold'], seed_no=s, arm=a, L=L, P=0, kv=K4)
    if a == 'S': m.update(codec='signed', kv=T[0], kvl=T)      # D's final widths, block by block, from the start
    if a == 'F': m.update(codec='signed', kv=[[0, 16, 16], [128, 4, 4], [128 * (p + 1), 2, 2]])      # static, spare bytes on the prefix: p blocks of 4 bit, the rest 2 bit, no rewriting
    if a == 'D': m.update(codec='signed', bud=bud, order='old', rr='signed', fin=PM)
    return dict(base, rid=f"{a}_{x['unit']}_s{s}", group=x['unit'], prompt_ids=x['prompt_ids'], hist=[], t_b=1, after='free', seed=19600000 + 10000 * s + i, n_end=n, meta=m)
w = lambda n, R: json.dump(dict(plan=plan, rows=R), open(f'{D}/{n}.json', 'w'))
for s in (1, 2):
    for j in range(36): w(f'm{s}_{j:02d}', [row(x, a, s, i) for i, x in list(enumerate(I))[j::36] for a in 'DSF'])
c = lambda k: (min(v[k] for v in INFO), max(v[k] for v in INFO)); print('stored blocks', c(0), 'D = S bytes', c(1), 'F: 4-bit blocks', c(2), 'bytes', c(3), 'first lowering at total tokens', c(4), 'blocks above the final widths at the cap', c(5)); assert c(1)[1] <= BUD and c(3)[1] <= BUD
w('smoke', [row(x, a, 9, i, 1400, 4194304 + (BUD - 4194304) * 21 // 518) for i, x in enumerate(I[:4]) for a in 'DRSF']); print('sets 2 x 36, rows', len(I) * 6, 'base keys', sorted(base)); print('MK DONE')
