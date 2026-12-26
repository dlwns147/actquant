"""read198.py: frozen reading of step 1 (plan.md as amended after p1), written before any output. st row i = [log p(gen[i + 1]), log p(</think>), ., entropy, .]; positive = the plan is worse than R3"""
import json, numpy as np, mk198 as K
TE = K.TE; T = K.texts(); D = {a: {r['group']: np.array(r['st'], float) for k in range(K.NP) for r in map(json.loads, open(K.O + f'{a}_{k}.jsonl'))} for a in K.ARMS}
lo = lambda l: l - np.log1p(-np.exp(np.minimum(l, -1e-4))); Q = ('think', 't<2048', 't<4096', 't<6144', 't>=6144', 'before', 'after', 'early', 'sure', 'slip', 'close')
PL = {x['group']: len(x['prompt_ids']) for k in range(K.NP) for x in json.load(open(K.S + f'R3_{k}.json'))['rows']}; PR = next(n for n in range(9000) if K.widths('AL', K.blk(n), 100) > 0); [y.update(p=PL[y['group']]) for y in T]; print('AL lowers first at', PR, 'cached tokens')      # partner p2: split of the thinking loss there
def one(a, y):
    h = y['hist']; e, p = (D[b][y['group']][:len(h) - 1] for b in ('R3', a)); assert len(e) == len(p) == len(h) - 1; n = h.index(TE) if y['stopped'] else len(h); d = e[:, 0] - p[:, 0]; t = d[:n - 1]; o = [t.sum(), *(t[i:i + 2048 if i < 6144 else None].sum() for i in range(0, 8192, 2048)), t[:PR - y['p']].sum(), t[PR - y['p']:].sum(), np.exp(e[:n - 1, 1]).sum() - np.exp(p[:n - 1, 1]).sum(), 100 * (np.exp(e[:n - 1, 0]) - np.exp(p[:n - 1, 0]))[e[:n - 1, 0] >= np.log(.99)].sum()]
    if not y['stopped']: return o + [np.nan] * 2
    s = e[n:, 0] >= np.log(.99); return o + [100 * (np.exp(e[n:, 0][s]) - np.exp(p[n:, 0][s])).sum(), lo(e[n - 1, 1]) - lo(p[n - 1, 1])]
V = {a: np.array([one(a, y) for y in T]) for a in K.ARMS if a != 'R3'}; f = np.array([y['stopped'] for y in T]); z = np.array([y['task'] == 'zebra' for y in T]); rng = np.random.default_rng(198); w_ = np.array([y['p'] + len(y['hist']) >= PR for y in T])
def ci(d, c=95): q = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [50 - c / 2, 50 + c / 2]); return d.mean(), *q
s = lambda v: '%+.3f [%+.3f, %+.3f]' % v
for nm, u in (('all', f | True), ('finished', f), ('finished before pressure', f & ~w_), ('finished after pressure', f & w_), ('still thinking at 8,192', ~f), ('maths', ~z), ('puzzles', z)):
    k = [i for i in range(len(Q)) if i < 9 or nm[:8] == 'finished']; print('==', nm, u.sum(), 'texts, nat a text; early = expected closes lost; sure / slip = probability x 100 lost at tokens R3 gives p >= .99, thinking / answer')
    for a in V: print(a, ' | '.join(f'{Q[i]} {s(ci(V[a][u, i]))}' for i in k))
    for a, b in (('PE', 'PF'), ('PF', 'AL'), ('PE', 'AL'), ('AS', 'PF')): print(a, '-', b, ' | '.join(f'{Q[i]} {s(ci(V[a][u, i] - V[b][u, i]))}' for i in k))
ok = []
for q, i, u in (('think', 0, f | True), ('slip', 9, f), ('close', 10, f)):      # three measures: 98.3 % intervals
    a, b = ci(V['PE'][u, i] - V['PF'][u, i], 98.33), ci(V['PF'][u, i] - V['AL'][u, i], 98.33); w = a[1] > 0 and abs(b[0]) < a[0] / 2; ok += [q] * w; print('FROZEN', q, 'PE - PF', s(a), 'PF - AL', s(b), '->', 'ORDER SHOWN' if w else 'PE worse, but PF far from AL' if a[1] > 0 else 'no order')
print('FROZEN:', 'FIXED TEXT SHOWS THE ORDER in ' + ', '.join(ok) if ok else 'NOT SHOWN on fixed text by these measures')
