"""readv.py = readu.py on ONE card and driver (U3_0, U3_1, U4_0, U4_1 on L40S): KV 4 bit throughout against 3 bit on the 109 fixed texts; control: route of brj190 at 3 bit = R3_1"""
import json, numpy as np, mk198 as K
T = K.texts(); g = lambda n: {r['group']: r for r in map(json.loads, open(K.O + n + '.jsonl'))}; a, b = g('U3a_1'), g('R3_1'); print('control: texts equal in every step', sum(a[k]['st'] == b[k]['st'] and a[k]['gen'] == b[k]['gen'] for k in b), 'of', len(b)); print('largest log p difference', max(np.abs(np.array(a[k]['st'])[:, 0] - np.array(b[k]['st'])[:, 0])[:len(b[k]['gen']) - 2].max() for k in b))
R, U = ({**g(n + '_0'), **g(n + '_1')} for n in ('U3', 'U4')); rng = np.random.default_rng(198); V = []
for y in T:
    h = y['hist']; n = h.index(K.TE) if y['stopped'] else len(h); e, p = (np.array(x[y['group']]['st'], float) for x in (R, U)); d = (e[:, 0] - p[:, 0])[:n - 1]; s = e[:n - 1, 0] >= np.log(.99); V.append([d.sum(), 100 * (np.exp(e[:n - 1, 0]) - np.exp(p[:n - 1, 0]))[s].sum(), np.abs(d).sum(), n])
V = np.array(V); f = np.array([y['stopped'] for y in T]); z = np.array([y['task'] == 'zebra' for y in T]); ci = lambda d: '%+.1f [%+.1f, %+.1f]' % (d.mean(), *np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]))
for nm, u in (('all', f | True), ('finished', f), ('still thinking', ~f), ('maths', ~z), ('puzzles', z)): print(nm, u.sum(), 'distance, nat a text', ci(V[u, 0]), '| at sure tokens x 100', ci(V[u, 1]))
