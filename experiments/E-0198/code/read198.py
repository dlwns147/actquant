"""read198.py: frozen reading of step 1 (plan.md), written before any output. st row i = [log p(gen[i + 1]), log p(</think>), ., entropy, .]; positive = the plan is worse than R3"""
import json, numpy as np, mk198 as K
TE = 248069; T = K.texts(); D = {a: {r['rid']: np.array(r['st'], float) for k in (0, 1) for r in map(json.loads, open(K.O + f'{a}_{k}.jsonl'))} for a in K.ARMS}
lo = lambda l: l - np.log1p(-np.exp(np.minimum(l, -1e-4))); Q = ('think', 'third1', 'third2', 'third3', 'slip', 'close')
def one(a, x):
    h = x['hist']; n = h.index(TE); e, p = (D[b][x['rid']][:len(h) - 1] for b in ('R3', a)); d = e[:, 0] - p[:, 0]; assert len(d) == len(h) - 1; t = d[:n - 1]; c = np.array_split(t, 3); s = e[n:, 0] >= np.log(.99)
    return [t.sum(), *(v.sum() for v in c), 100 * (np.exp(e[n:, 0][s]) - np.exp(p[n:, 0][s])).sum(), lo(e[n - 1, 1]) - lo(p[n - 1, 1])]
V = {a: np.array([one(a, v[0]) for v in T]) for a in K.ARMS if a != 'R3'}; z = np.array([v[0]['meta']['task'] == 'zebra' for v in T]); rng = np.random.default_rng(198)
def ci(d): q = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]); return d.mean(), *q
s = lambda v: '%+.2f [%+.2f, %+.2f]' % v
for nm, u in (('all', z | True), ('maths', ~z), ('puzzles', z)):
    print('==', nm, u.sum(), 'texts, nat a text (slip: probability x 100)')
    for a in V: print(a, ' | '.join(f'{q} {s(ci(V[a][u, i]))}' for i, q in enumerate(Q)))
    for a, b in (('PE', 'PF'), ('PF', 'AL'), ('PE', 'AL'), ('PM', 'PF'), ('AS', 'PF')): print(a, '-', b, ' | '.join(f'{q} {s(ci(V[a][u, i] - V[b][u, i]))}' for i, q in enumerate(Q)))
a, b = ci(V['PE'][:, 0] - V['PF'][:, 0]), ci(V['PF'][:, 0] - V['AL'][:, 0])
print('FROZEN:', 'NOT SEEN' if a[1] <= 0 else 'FIXED TEXT SHOWS THE ORDER' if abs(b[0]) < a[0] / 2 else 'SUMMED DAMAGE IS NOT IT' if b[0] >= a[0] / 2 else 'OPEN: AL worse than PF')
