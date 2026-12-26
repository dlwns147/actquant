"""mk198ap.py go | check | read   step 1b: E-0194's plan AP (last L layers at 3 bit, L of that run) on the same 109 fixed texts: held-out check of 'loss while thinking orders accuracy'"""
import sys, json, glob, numpy as np, mk198 as K
if sys.argv[1] == 'go':
    P = {x['group']: x['meta'] for f in glob.glob(K.A + 'E-0191/specs/bd15AP_0?.json') for x in json.load(open(f))['rows']}
    for k in range(K.NP):
        d = json.load(open(K.S + f'AS_{k}.json'))
        for x in d['rows']: L = P[x['group']]['L']; x['rid'] = x['group'] + '~AP'; x['meta'].update(arm='AP', j='SPl', L=L); assert P[x['group']]['M'] == K.M
        json.dump(d, open(K.S + f'AP_{k}.json', 'w')); print('AP', k, len(d['rows']))
elif sys.argv[1] == 'check':
    for k in range(K.NP):
        q = np.load(K.O + f'AP_{k}.jsonl.j107.npz'); R = json.load(open(K.S + f'AP_{k}.json'))['rows']; G = {r['group']: r for r in map(json.loads, open(K.O + f'AP_{k}.jsonl'))}; led, n2l = q['ledger'], q['n2l']
        for r, x in enumerate(R):
            L, p = x['meta']['L'], len(x['prompt_ids']); assert G[x['group']]['gen'][:len(x['hist'])] == x['hist']
            for n in range(p + 1, int(q['last'][r]) + 1): t = K.blk(n); assert n2l[r, :, n].tolist() == [t] * (8 - L) + [0] * L and led[r, n] <= K.M, (x['group'], n)
        print('AP', k, 'texts, widths and ledger PASS')
else:
    T = K.texts(); D = {a: {r['group']: np.array(r['st'], float) for k in range(K.NP) for r in map(json.loads, open(K.O + f'{a}_{k}.jsonl'))} for a in ('R3', 'AS', 'PF', 'PE', 'AL', 'AP')}; rng = np.random.default_rng(198)
    def th(a, y): h = y['hist']; n = h.index(K.TE) if y['stopped'] else len(h); return (D['R3'][y['group']][:n - 1, 0] - D[a][y['group']][:n - 1, 0]).sum()
    V = {a: np.array([th(a, y) for y in T]) for a in D if a != 'R3'}; ix = rng.integers(0, len(T), (10000, len(T))); ci = lambda d: '%+.1f [%+.1f, %+.1f]' % (d.mean(), *np.percentile(d[ix].mean(1), [2.5, 97.5]))
    for a in V: print(a, ci(V[a]))
    a, b, c = V['AP'] - V['PF'], V['AP'] - V['AS'], V['AS'] - V['PF']; print('AP - PF', ci(a), '| AP - AS', ci(b), '| share of the way from PF to AS %.2f' % (a.mean() / c.mean())); lo = np.percentile(a[ix].mean(1), 2.5); print('accuracy forecast from the line of the other four: %.1f (on file 28.5)' % (43.35 - .0997 * V['AP'].mean())); print('FROZEN:', 'HELD: AP sits with the bad plans' if lo > 0 and abs(b.mean()) < c.mean() / 2 else 'BROKEN: the loss does not put AP where its accuracy is')
