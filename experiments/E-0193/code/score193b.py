"""score193.py: step 1 by the frozen readings (plan.md). container, any cwd. All four arms must be complete."""
import json, os, subprocess, sys
import numpy as np
from transformers import AutoTokenizer
B = '/SSD/actquant_rloop'; E = f'{B}/E-0193'; Q = f'{B}/E-0190/results'; os.makedirs(f'{E}/res', exist_ok=True); A = ['NOSW', 'BULK', 'rK', 'rV']; T = AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16'); P = []; X = {}
fo = lambda a: f'{E}/out/' + (a if a[0] == 'r' else 'fork_' + a) + '.jsonl'
for a in A:
    assert os.path.exists(fo(a)+'.info.json'), a; R = [json.loads(l) for l in open(fo(a))]; assert len(R) == 121
    for r in R: X[a, r['rid']] = r
    for t in ('math', 'zebra'):
        fn = f'{E}/res/rows_{a}_{t}.jsonl'
        with open(fn, 'w') as h:
            for r in R:
                if r['meta']['task'] == t: h.write(json.dumps(dict(model='hybrid', bench=t, task=t, arm=a, seed=r['seed'], id=r['rid'], idx=r['meta']['idx'], gold=r['meta']['gold'], gen_ids=r['gen'], hit_cap=not r['stopped'], prompt_len=len(r['prompt_ids']), n_tokens=len(r['gen']), n_gen=len(r['gen']), text=T.decode(r['gen'], skip_special_tokens=False))) + '\n')
        P.append(subprocess.Popen([sys.executable, f'{B}/E-0169/p3/score169.py', fn, '--task', t, '--out', f'{E}/res/pu_{a}_{t}.jsonl'], stdout=subprocess.DEVNULL))
assert all(p.wait() == 0 for p in P)
S = {(a, u['id']): (100 * float(u['value']), 100 * float(u['hit_cap']), u['n_gen']) for a in A for t in ('math', 'zebra') for u in map(json.loads, open(f'{E}/res/pu_{a}_{t}.jsonl'))}
rid = sorted({k for _, k in S}); G = {k: X['NOSW', k]['group'] for k in rid}; rep = {k: X['NOSW', k]['meta'].get('rep') for k in rid}; tk = {k: X['NOSW', k]['meta']['task'] for k in rid}
def bc(d, g):   # cluster bootstrap by item
    u = sorted(set(g)); n = np.array([g.count(z) for z in u]); s = np.array([sum(x for x, y in zip(d, g) if y == z) for z in u]); ix = np.random.default_rng(0).integers(0, len(u), (10000, len(u))); b = s[ix].sum(1) / n[ix].sum(1); return [round(float(v), 2) for v in (np.mean(d), *np.percentile(b, (2.5, 97.5)))]
rec = lambda d, n: {u['id']: 100 * float(u['value']) for t in ('math', 'zebra') for u in map(json.loads, open(f'{Q}/{d}/pu_{n}_{t}.jsonl'))}
k3, k2 = rec('s2', 'RSR'), rec('s4', 'RH2'); fork = {G[k]: k for k in rid if rep[k] is None}; assert len(k3) == 634 and set(k3) == set(k2) and len(fork) == 88 and set(fork) <= set(k3); I = sorted(k3); task = {i: ('math' if i in {u for u in fork if tk[fork[u]] == 'math'} else None) for i in I}
o = {}
print('121 forked texts'); 
for n, K in (('all', rid), ('math', [k for k in rid if tk[k] == 'math']), ('zebra', [k for k in rid if tk[k] == 'zebra'])):
    g = [G[k] for k in K]; v = {a: np.array([S[a, k] for k in K]) for a in A}
    for a in A: print(n, len(K), a, 'right %.1f cap %.1f tokens %.0f' % tuple(v[a].mean(0)))
    for c, d in {'NOSW - BULK': v['NOSW'] - v['BULK'], 'NOSW - Konly': v['NOSW'] - v['rK'], 'NOSW - Vonly': v['NOSW'] - v['rV'], 'Vonly - Konly': v['rV'] - v['rK']}.items(): o[f'{n}|{c}'] = r = [bc(list(d[:, j]), g) for j in (0, 1)]; print(n, c, 'right', r[0], 'cap', r[1])
print('634 items: static K2 %.1f, recorded K3 %.1f' % (np.mean([k2[i] for i in I]), np.mean([k3[i] for i in I])))
for a in A:
    z = np.array([S[a, fork[i]][0] if i in fork else k3[i] for i in I]); d = z - np.array([k2[i] for i in I]); o[f'634|{a} - static'] = r = bc(list(d), I); print('634', a, '%.1f' % z.mean(), '- static', r)
L, k_, v_ = (o[f'all|NOSW - {x}'][0][0] for x in ('BULK', 'Konly', 'Vonly')); print('3b shares of the loss: K', round(k_ / L, 2), 'V', round(v_ / L, 2), 'ROUTING' if k_ >= 2 / 3 * L and v_ <= L / 3 else 'CONTENT' if v_ >= 2 / 3 * L and k_ <= L / 3 else 'BOTH')
json.dump(o, open(f'{E}/res/step3b.json', 'w'), indent=1)
