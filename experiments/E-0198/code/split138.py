"""split138.py (host, no GPU): track kv's part of E-0194 step 138, asked by partner p11 of E-0198; FROZEN 2026-12-27 01:4x, before any grade of step 138. D = KV 3 bit, oldest block to 2 bit when full; P = PM-KVQ as published (16 > 8 > 4 > 2); 634 items, 98.5 MB, one seed, natural, right by 16,384.
Each paired win is put where the WINNING answer was complete: EARLY = before D's first lowering of that prompt (D's KV was 3 bit all the way), LATE = after it. E and L in points of all items, E + L = D - P; 10,000 draws over items.
READING, only if D - P has its interval above 0: EARLY if E's interval is above 0 and E >= 2/3 of D - P (look at early precision / codec / PM-KVQ's own early halvings); LATE if L's is and L >= 2/3 (block choice: test on matched continuations at the same codec and bytes); else NOT LOCATED. If D - P is not above 0: no reading, the numbers are printed.
LIMIT: a win says where the winner answered, not where the loser went wrong: a late win can have an early cause. The two arms differ in codec, order, unit (layer / block) and widths together: no single factor gets credit"""
import json, glob, os, re, numpy as np, mk198 as K, mk198x as X
B = K.A + 'E-0194/b/'; R = B + 'results/'; M = 98510688; rg = np.random.default_rng(0); TK = ('math', 'zebra')
import mk198h as Z
V = {}
for a in 'DP':
    V[a] = {}
    for t in TK:
        f = R + f'pu_d38{a}_{t}.jsonl'; assert os.path.exists(f), ('not graded yet', f)
        for s in ('', '_e35'):
            if os.path.exists(f.replace('.jsonl', s + '.jsonl')): V[a] |= {(t, u['id']): (u['value'] > 0 and not u['hit_cap'], not u['hit_cap'], u['n_gen']) for u in map(json.loads, open(f.replace('.jsonl', s + '.jsonl')))}
I = sorted(V['D']); assert len(I) == 634 and set(I) == set(V['P']); pl, rec = {}, {}
for f in glob.glob(B + 'd38D_*.jsonl'):
    if not re.fullmatch(r'd38D_\d\d[ab]?\.jsonl', os.path.basename(f)): continue
    q = np.load(f + '.j107.npz'); g = [r['group'] for r in map(json.loads, open(f))]; o = {str(n): i for i, n in enumerate(q['rids'])}
    for x in g: i = next(i for n, i in o.items() if n.startswith(x + '_')); pl[x] = int(q['plen'][i]); rec[x] = int(q['first'][i])
fl = np.array([next(n for n in range(1, 16384) if Z.low(K.blk(pl[g] + n), M)) for _, g in I]); bad = sum(rec[g] >= 0 and rec[g] - pl[g] != f for (_, g), f in zip(I, fl)); print('first lowering of D, generated token: min median max', fl.min(), np.median(fl), fl.max(), '| items where the record differs from the formula', bad); assert bad == 0
D, P = (np.array([V[a][k] for k in I], float) for a in 'DP'); w = (D[:, 0] > 0) & (P[:, 0] == 0); l = (P[:, 0] > 0) & (D[:, 0] == 0); eD, eP = D[:, 2] < fl, P[:, 2] < fl
ix = rg.integers(0, 634, (10000, 634)); ci = lambda d: (100 * d.mean(), *np.percentile(100 * d[ix].mean(1), (2.5, 97.5))); q = lambda x: '%+.1f [%.1f, %.1f]' % x
T, E, L = ci(w * 1. - l), ci((w & eD) * 1. - (l & eP)), ci((w & ~eD) * 1. - (l & ~eP)); z = np.array([k[0] == 'zebra' for k in I])
print('right by 16,384: oldest first %.1f, PM-KVQ %.1f | D - P' % (100 * D[:, 0].mean(), 100 * P[:, 0].mean()), q(T), '| EARLY', q(E), '| LATE', q(L), '| items still running in D at the lowering %.0f %%' % (100 * (~eD).mean()))
print('READING:', 'no reading, D - P not above 0' if T[1] <= 0 else 'EARLY' if E[1] > 0 and E[0] >= 2 / 3 * T[0] else 'LATE' if L[1] > 0 and L[0] >= 2 / 3 * T[0] else 'NOT LOCATED')
for n, a, e, o in (('only oldest first right', w, eD, P), ('only PM-KVQ right', l, eP, D)): print(n, int(a.sum()), 'early', int((a & e).sum()), 'late', int((a & ~e).sum()), '| the loser had not ended', int((a & (o[:, 1] == 0)).sum()), 'ended wrong', int((a & (o[:, 1] > 0)).sum()), '| puzzles', int((a & z).sum()))
print('END')
