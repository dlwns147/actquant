"""mkd190.py: last width diagnostic (plan.md, consult 1223-0755). bits_W5E.npy = W5S with every head of layers 1-6 that DB7 holds at >= 6 bits and W5S below 6 raised to its DB7 width, EXTRA bytes (no donor). specs/d{ARM}_{k}.json: 200 non-benchmark prompts (E-0182 batch a, via E-0184 nb specs, arm R0), seed + k * 1e6. repo root"""
import json, glob, numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; D7 = np.load('experiments/E-0189/code/bits_DB7.npy').ravel(); W = np.load('experiments/E-0190/code/bits_W5S.npy').ravel(); L = np.arange(768) // 32
m = (L >= 1) & (L <= 6) & (D7 >= 6) & (W < 6); E = W.copy(); E[m] = D7[m]; np.save('experiments/E-0190/code/bits_W5E.npy', E); print('heads', m.sum(), 'per layer', np.bincount(L[m], minlength=7).tolist(), 'extra code bytes', int((E - W).sum() * 16384 / 8))
R = [r for f in sorted(glob.glob(A + 'E-0184/specs/nb_0?.json')) for r in json.load(open(f))['rows'] if r['meta']['arm'] == 'R0']; assert len(R) == 200 == len({r['group'] for r in R})
act = json.load(open(A + 'E-0187/specs/ex_07.json'))['rows'][0]['actions']
for a, p in dict(W5S='W5S', W5E='W5E', DBR='DB7', RSR='HX1017', EE='HX1017').items():
    for k in (0, 1):
        q = []
        for r in R:
            r = json.loads(json.dumps(r)); assert r['actions'] == [] and r['t_b'] == 1 and r['n_end'] == 16384; r['seed'] += k * 10 ** 6; r['rid'] = f"{r['group']}_{a}_k{k}"; r['meta'].update(arm=a, rep=k)
            r.update(dict(actions=act, sched=[]) if a == 'EE' else dict(sched=[[1, ['rsr']]])); q.append(r)
        json.dump(dict(plan=p, rows=q), open(A + f'E-0190/specs/d{a}_{k}.json', 'w'))
