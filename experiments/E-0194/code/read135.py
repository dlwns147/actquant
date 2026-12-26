"""read135.py (host): step 135, frozen reading (plan.md as changed 12-26 22:5x), written before any grade: exact state SX against HL (HX1017 7 MB, same KV schedule), 183 items x 2 seeds, natural right by 16,384, mean of the two seeds an item. HL of a text that never reaches the first lowering is its H3 text: track kv writes pu_HL{0,1} for all 366"""
import json, os, sys, numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; a0 = A + 'E-0194/b/results/pu_d35SX'; b0 = A + 'E-0198/out/results/pu_HL'; X = json.load(open(A + 'E-0198/specs/items_h.json')); I = [(x['meta']['task'], x['group']) for x in X]; hd = np.array([x['meta']['src'] == 'hard' for x in X]); rg = np.random.default_rng(0)
def load(b, s):
    y = {(t, u['id']): (u['value'] > 0, 10 ** 6 if u['hit_cap'] else u['n_gen']) for t in ('math', 'zebra') for u in map(json.loads, open(f'{b}{s}_{t}.jsonl'))}; return np.array([y[k] for k in I], float)
V = {(n, s): load(b, s) for n, b in (('SX', a0), ('HL', b0), ('HC', b0[:-1] + 'C'), ('H3', b0[:-1] + '3')) for s in (0, 1)}; assert len(I) == 183
def ci(d): m = d[rg.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.percentile(m, (2.5, 97.5))
q = lambda t: '%+.1f [%.1f, %.1f]' % t; r = lambda n, c: sum(100. * (V[n, s][:, 0] > 0) * (V[n, s][:, 1] <= c) for s in (0, 1)) / 2; tk = lambda n, c: sum(np.minimum(V[n, s][:, 1], c) for s in (0, 1)) / 2
for nm, j in (('all', hd | ~hd), ('hard', hd), ('development', ~hd), ('maths', np.array([k[0] == 'math' for k in I])), ('puzzles', np.array([k[0] == 'zebra' for k in I]))):
    for c in (8192, 16384):
        o = np.concatenate([(V['SX', s][:, 1] <= c) & (V['HL', s][:, 1] <= c) & j for s in (0, 1)]); g = lambda n: 100 * np.concatenate([V[n, s][:, 0] > 0 for s in (0, 1)])[o].mean() if o.any() else np.nan
        print('##', nm, j.sum(), 'by', c, 'SX %.1f HL %.1f' % (r('SX', c)[j].mean(), r('HL', c)[j].mean()), q(ci((r('SX', c) - r('HL', c))[j])), '| tokens SX - HL', q(ci((tk('SX', c) - tk('HL', c))[j])), '| both ended %d: right %.1f / %.1f' % (o.sum(), g('SX'), g('HL')))
# track kv's partner p9, 12-27 00:28, before any HL grade: HL is a replay in another batch size; HC = KV 3 bit replayed in HL's own batch. Second estimate of the state effect: (SX - H3) + (HC - HL). A word holds only when both estimates give it
w = lambda x: 'ROOM FOR STATE' if x[1] > 0 else 'NONE (a more exact state does not pay; nothing said of budgets between)' if x[2] < 5 else 'OPEN'
R = lambda n: r(n, 16384); x = ci(R('SX') - R('HL')); y = ci(R('SX') - R('H3') + R('HC') - R('HL')); print('SX - HL', q(x), w(x), '| (SX - H3) + (HC - HL)', q(y), w(y)); print('FROZEN 135:', w(x) if w(x) == w(y) else 'OPEN (the two estimates give different words)')
