"""readh.py (host): step 1e, frozen 2026-12-26 before any output was read (plan.md; partner p5, p6). Two seeds, mean inside an item, 10,000 draws over items. Words: COSTS >= 3 with the interval above 0; SMALL upper end < 3; else OPEN.
 (1) A = H4 - H3, right by 16,384, 183 items. (2) the loss seen in step 1d, 90 hard items, right by 8,192: N4 - H3 (3 bit itself; and H4 - H3, same cards) and H3 - AL (the lowering, all exposed).
 Beside, no verdict: both / only one run of the original beyond 8,192; hard / development; tokens to the answer censored at the cap; share of H3 texts that reach HL's first lowering"""
import json, os, numpy as np, mk198 as K, mk198h as Z
R = K.O + 'results/'; X = Z.items(); I = [(x['meta']['task'], x['group']) for x in X]; hd = np.array([x['meta']['src'] == 'hard' for x in X]); rg = np.random.default_rng(0)
def load(fs):
    y = {}
    for t, f in fs:
        if os.path.exists(f): y |= {(t, u['id']): (u['value'] > 0, 10 ** 6 if u['hit_cap'] else u['n_gen']) for u in map(json.loads, open(f))}
    return np.array([y.get(k, (np.nan, np.nan)) for k in I], float)
TK = ('math', 'zebra'); V = {a + str(s): load([(t, R + f'pu_{a}{s}_{t}.jsonl') for t in TK]) for a in ('H3', 'H4') for s in (0, 1)}; assert not any(np.isnan(v).any() for v in V.values())
W = K.A + 'E-0197/out/results/'; V |= dict(N40=load([(t, R + f'pu_N4a_{t}.jsonl') for t in TK]), N41=load([(t, R + f'pu_N4b_{t}.jsonl') for t in TK]), AL0=load([(t, K.A + f'E-0194/b/results/pu_d15AL_{t}.jsonl') for t in TK]), AL1=load([(t, W + f'pu_QL_{t}.jsonl') for t in TK]))
r = lambda a, n: 100. * sum((V[a + s][:, 0] > 0) & (V[a + s][:, 1] <= n) for s in '01') / 2; tk = lambda a, n: sum(np.minimum(V[a + s][:, 1], n) for s in '01') / 2
def ci(d): m = d[rg.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.percentile(m, (2.5, 97.5))
q = lambda x: '%+.1f [%.1f, %.1f]' % x; w = lambda x: 'COSTS' if x[0] >= 3 and x[1] > 0 else 'SMALL' if x[2] < 3 else 'OPEN'
x = ci(r('H4', 16384) - r('H3', 16384)); print('(1) A, by 16,384, 183 items: 4 bit %.1f, 3 bit %.1f, difference' % (r('H4', 16384).mean(), r('H3', 16384).mean()), q(x), 'READING 3 bit itself:', w(x))
h = hd; print('(2) 90 hard items by 8,192: 4 bit N4 %.1f (H4 %.1f), 3 bit %.1f, lowered when full %.1f' % tuple(r(a, 8192)[h].mean() for a in ('N4', 'H4', 'H3', 'AL')))
c = {}
for nm, a, b in (('3 bit itself, N4 - H3', 'N4', 'H3'), ('3 bit itself, same cards, H4 - H3', 'H4', 'H3'), ('the lowering, H3 - AL', 'H3', 'AL')): x = ci((r(a, 8192) - r(b, 8192))[h]); c[nm[:12] + a] = w(x); print('   ', nm, q(x), 'READING', w(x))
u, v = (np.concatenate([((V[x + s][:, 0] > 0) & (V[x + s][:, 1] <= 8192))[h] for s in '01']) for x in ('N4', 'H4')); print('    card control H4 - N4', q(ci((r('H4', 8192) - r('N4', 8192))[h])), '| of 180 attempts only H4', int((v & ~u).sum()), 'only N4', int((u & ~v).sum()))
y = ci((r('N4', 8192) - r('AL', 8192) - r('H4', 8192) + r('H3', 8192))[h]); print('    the lowering with the execution shift taken out, (N4 - AL) - (H4 - H3):', q(y), 'READING', w(y))
ok = c['3 bit itselfN4'] == c['3 bit itselfH4'] and w(y) == c['the loweringH3']; print('    ATTRIBUTION of the +10:', 'as read above, provisional' if ok else 'LOWERING LEFT OPEN: the change of card and batch moves a verdict; H4 - H3 is the matched estimate; matched continuations (mk198x.py) decide (partner p7, p8)')
L = []
for i in (1, 2): L.append({z['group']: len(z['gen']) if z['stopped'] and K.TE in z['gen'] else 10 ** 6 for z in map(json.loads, open(K.A + f'E-0194/b/ref130_{i}.jsonl'))})
for i, n in enumerate(('REF', 'REF2')):
    for t in TK: L[i] |= {z['id']: len(z['gen_ids']) if not z['hit_cap'] and K.TE in z['gen_ids'] else 10 ** 6 for z in map(json.loads, open(K.A + f'E-0194/b/results/rows_{n}_{t}.jsonl'))}
both = np.array([min(L[0][g], L[1][g]) > 8192 for _, g in I])
for nm, j in (('all', hd | ~hd), ('hard', hd), ('development', ~hd), ('original beyond 8,192 in both runs', both), ('in only one', ~both)):
    print('##', nm, j.sum(), *('| by %d: 4 bit %.1f 3 bit %.1f diff %s, tokens 3 - 4 bit %s' % (n, r('H4', n)[j].mean(), r('H3', n)[j].mean(), q(ci((r('H4', n) - r('H3', n))[j])), q(ci((tk('H3', n) - tk('H4', n))[j]))) for n in (8192, 16384)))
for n, j in ((8192, hd), (16384, hd | ~hd)):      # user 12-26 22:37: natural only; right among texts both arms ended
    o = [(V['H4' + s_][:, 1] <= n) & (V['H3' + s_][:, 1] <= n) & j for s_ in '01']; f = lambda a: 100 * np.concatenate([V[a + s_][u, 0] > 0 for s_, u in zip('01', o)]).mean(); g = lambda a: 100 * np.concatenate([V[a + s_][j, 1] <= n for s_ in '01']).mean(); print('by %d, %d items: ended 4 bit %.1f 3 bit %.1f | right among the %d attempts both ended: %.1f / %.1f' % (n, j.sum(), g('H4'), g('H3'), sum(int(u.sum()) for u in o), f('H4'), f('H3')))
for a in ('H3', 'H4'):
    p_ = K.O + f'E_{a}.jsonl'; print(a, 'texts under the end rule (ended inside the thinking, went on after </think>)', len([1 for l in open(p_) if '#pad' not in json.loads(l)['rid']]) if os.path.exists(p_) else 0, 'of 366')
fl = np.array([next(n for n in range(1, Z.CAP) if Z.low(K.blk(len(x['prompt_ids']) + n), Z.cap(len(x['prompt_ids']))[2])) for x in X]); e = [V['H3' + s][:, 1] > fl for s in '01']; print('H3 texts that reach the first lowering of HL:', [int(u.sum()) for u in e], 'of 183 each; right among them', [round(100 * V['H3' + s][u, 0].mean(), 1) for s, u in zip('01', e)]); print('END')
