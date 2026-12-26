"""read138.py (host): step 138, frozen reading of plan.md, written before any grade. Arms on file among S D P J; natural right by 16,384 (and 8,192); groups by the original's WHOLE text, later of its two runs"""
import json, os, numpy as np
od = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'; TK = ('math', 'zebra'); TE = 248069; rg = np.random.default_rng(0); J = lambda f: map(json.loads, open(f))
P = {a: {(t, u['id']): (u['value'] > 0, 10 ** 6 if u['hit_cap'] else u['n_gen']) for t in TK for u in J(od + f'pu_d38{a}_{t}.jsonl')} for a in 'SDPJ' if all(os.path.exists(od + f'pu_d38{a}_{t}.jsonl') for t in TK)}
I = sorted(next(iter(P.values()))); assert len(I) == 634 and all(set(p) == set(I) for p in P.values()); print('arms', list(P))
W = [{(t, r['id']): len(r['gen_ids']) if TE in r['gen_ids'] and len(r['gen_ids']) < 16384 else 10 ** 6 for t in TK for r in J(od + f'rows_{s}_{t}.jsonl')} for s in ('REF', 'REF2')]; B = np.array([max(w[k] for w in W) for k in I]); T = np.array([k[0] == 'math' for k in I])
V = {a: np.array([p[k] for k in I], float) for a, p in P.items()}; one = lambda a, c: 100. * (V[a][:, 0] > 0) * (V[a][:, 1] <= c); en = lambda a, c: V[a][:, 1] <= c
def ci(d): m = d[rg.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.percentile(m, (2.5, 97.5))
q = lambda t: '%+.1f [%.1f, %.1f]' % t; F = {}
for nm, j in (('all', B > 0), ('original ends by 4,096', B <= 4096), ('4,096-8,192', (B > 4096) & (B <= 8192)), ('8,192-16,384', (B > 8192) & (B <= 16384)), ('not in 16,384', B > 16384), ('maths', T), ('puzzles', ~T)):
    for c in (16384, 8192):
        print('##', nm, j.sum(), 'by', c, 'right / ended:', ' | '.join('%s %.1f / %.1f' % (a, one(a, c)[j].mean(), 100 * en(a, c)[j].mean()) for a in V))
        for x, y in (('D', 'S'), ('P', 'S'), ('D', 'P'), ('J', 'D'), ('J', 'S'), ('J', 'P')):
            if x in V and y in V:
                F[nm, c, x, y] = ci((one(x, c) - one(y, c))[j]); o = en(x, c) & en(y, c) & j; tk = np.minimum(V[x][:, 1], c) - np.minimum(V[y][:, 1], c); print('   %s - %s %s | tokens %s | both ended %d: right %d / %d' % (x, y, q(F[nm, c, x, y]), q(ci(tk[j])), o.sum(), (V[x][o, 0] > 0).sum(), (V[y][o, 0] > 0).sum()))
g = lambda x, y: F.get(('all', 16384, x, y)); r = g('D', 'S')
if r: print('FROZEN 138: DYNAMIC PAYS' if r[1] > 0 else 'FROZEN 138: dynamic OPEN (not shown)', q(r))
r = g('D', 'P')
if r: print('D - P (KV lowered when full against PM-KVQ as published; no claim)', q(r))
r = g('J', 'D')
if r: print('FROZEN 138:', 'JOINT PAYS' if r[1] > 0 else 'NOTHING IN THE STATE' if r[2] < 1.5 else 'joint OPEN', q(r))
# partner p69, added 12-27 01:5x before any grade: right / ended counts, all items kept, by cached tokens (prompt + text) at J's first KV lowering 9,984, D's 12,672, J's state conversion 14,080
SP = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'; PL = {x['group']: len(x['prompt_ids']) for k in range(14) for x in json.load(open(SP + f'bd38S_{k:02d}.json'))['rows']}; pl = np.array([PL[k[1]] for k in I]); cb = lambda a, c: (V[a][:, 0] > 0) & (V[a][:, 1] + pl <= c); eb = lambda a, c: V[a][:, 1] + pl <= c
for x, y in (('J', 'D'), ('D', 'S'), ('D', 'P')):
    if x in V and y in V:
        print('## by cached tokens', x, '/', y)
        for nm, j in (('all', B > 0), ('maths', T), ('puzzles', ~T), ('<=4,096', B <= 4096), ('4,096-8,192', (B > 4096) & (B <= 8192)), ('8,192-16,384', (B > 8192) & (B <= 16384)), ('not in 16,384', B > 16384)): print('  %-14s %3d' % (nm, j.sum()), ' | '.join('%s: right %d / %d (%s), ended %d / %d' % (lb, cb(x, c)[j].sum(), cb(y, c)[j].sum(), q(ci(100. * (cb(x, c).astype(float) - cb(y, c))[j])), eb(x, c)[j].sum(), eb(y, c)[j].sum()) for lb, c in (('9,984', 9984), ('12,672', 12672), ('14,080', 14080), ('end', 10 ** 5))))
