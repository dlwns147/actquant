"""E-0195 step 1 specs (plan.md): forced prefix token by token, then free. usage: mk1.py REC_DIR QTOPICS_SPECS OUT"""
import json, glob, sys, copy
O, S, D = sys.argv[1:4]; TE = 248069; C = 32768; E = 20992; BUD = 185000000; PM = [[2, 2], [3, 3], [3, 3], [3, 3], [2, 2], [2, 2], [2, 2], [2, 2]]; K4 = [[0, 16, 16], [128, 4, 4]]
P = {}; Z = {}; REC = {}; T = []
for f in glob.glob(S + '/dy_o?.json'):
    d = json.load(open(f)); plan = d['plan']; P.update({(r['meta']['seed_no'], r['meta']['unit']): r for r in d['rows']})
for f in sorted(glob.glob(S + '/dy_e[0-9][0-9].json')):
    for r in json.load(open(f))['rows']:
        if r['meta']['arm'] == 'EZ': Z[r['meta']['seed_no'], r['meta']['unit']] = r
for s, p in ((1, 'kn_c?'), (2, 'kk_e?')):
    for f in sorted(glob.glob(f'{O}/{p}.jsonl')):
        for r in map(json.loads, open(f)): REC[s, r['meta']['unit']] = r
assert len(Z) == 126
for n, k in enumerate(sorted(Z)):
    z, q, rec = Z[k], P[k], REC[k]; c = z['meta']['cut']; L = len(q['prompt_ids']); h = rec['gen'][:c]; assert L + c == E and z['prompt_ids'] == q['prompt_ids'] + h
    b = {x: z['meta'][x] for x in ('item', 'task', 'unit', 'gold', 'seed_no', 'cut', 'end0') if x in z['meta']}; s1, s2 = 19510000 + n, 19520000 + n
    f = lambda a, seed, **m: dict(q, rid=f'{a}_{k[1]}_s{k[0]}', group=k[1], hist=h, t_b=c, after='free', seed=seed, n_end=C, meta=dict(b, arm=a, L=L, P=0, **m))
    dyn = dict(kv=K4, codec='kvarn', bud=BUD, order='old', rr='merge', fin=PM); ex = dict(kv=[[0, 16, 16], [E, 4, 4]], kv2=K4)
    R = [f('R1', s1, kv=K4), f('R2', s2, kv=K4), f('M1', rec['seed'], **dyn), f('M2', s1, **dyn), f('X1', s1, **ex), f('X2', s2, **ex)]
    for r in R[4:]: r['meta']['P'] = c
    # Z2: the last forced token goes through a decode step, so that the first free token is drawn under the presence penalty (partner p1); gen[0] is that forced token. Z3: qtopics' form, first token from the prefill without the penalty
    z2 = dict(z, rid=f'Z2_{k[1]}_s{k[0]}', prompt_ids=z['prompt_ids'][:-1], hist=[h[-1]], t_b=1, seed=19530000 + n, n_end=C - c + 1, meta=dict(z['meta'], arm='Z2', L=E - 1, skip=1)); z3 = dict(z, rid=f'Z3_{k[1]}_s{k[0]}', seed=19530000 + n, meta=dict(z['meta'], arm='Z3'))
    T.append((R, (z2, z3), dict(f('G', rec['seed'], kv=K4), n_end=c + 300)))
w = lambda n, R: json.dump(dict(plan=plan, rows=R), open(f'{D}/{n}.json', 'w'))
for j in range(0, 126, 7): w(f'a_{j // 7:02d}', sum((t[0] for t in T[j:j + 7]), []))
for j in range(0, 126, 21): w(f'z_{j // 21}', sum((list(t[1]) for t in T[j:j + 21]), []))
sm = [copy.deepcopy(T[i][2]) for i in (0, 40, 80, 120)]
for i in (0, 40): r = copy.deepcopy(T[i][0][4]); r['rid'] += '_w'; r['n_end'] = r['t_b'] + 300; sm.append(r); r = copy.deepcopy(T[i][0][2]); r['rid'] += '_w'; r['n_end'] = r['t_b'] + 300; sm.append(r)
r = copy.deepcopy(T[0][1][0]); r['rid'] += '_w'; r['n_end'] = 300; sm.append(r); w('smoke', sm); json.dump({t[2]['rid']: REC[t[2]['meta']['seed_no'], t[2]['meta']['unit']]['gen'][t[2]['t_b']:t[2]['n_end']] for t in T}, open(f'{D}/gate.json', 'w')); print('texts', len(T), 'rows', 126 * 8, 'MK DONE')
