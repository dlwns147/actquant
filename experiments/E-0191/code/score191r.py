"""score191r.py: step 4c (a) (plan.md). Shifts from EX of P, F, R, X (rs_PLAN), and of A of step 4b on the same tokens; paired text bootstrap (10,000, rng 0); masks as score191i.py"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'; LG = lambda x: x - np.log1p(-np.exp(np.minimum(x, -1e-6))); B = np.random.default_rng(0).integers(0, 16, (10000, 16)); ci = lambda d: [round(float(v), 4) for v in (np.nanmean(d), *np.nanpercentile(np.nanmean(d[B], 1), (2.5, 97.5)))]; o = {}; S = {}
def load(f): z = np.load(D + f + '.jsonl.tok.npz'); return {(str(t), str(a)): w[:2048] for t, a, w in zip(z['text'], z['arm'], z['W'])}
for p in ('DB7', 'HX1017'):
    W, V = load('rs_' + p), load('in_' + p); T = sorted({t for t, _ in W}); assert len(T) == 16 and T == sorted({t for t, _ in V}); print('##', p, 'EX of the two runs, mean |d cue|', round(float(np.mean([np.abs(W[t, 'EX'][1:, 1] - V[t, 'EX'][1:, 1]).mean() for t in T])), 4))
    for n, c, f in (('cue', 1, np.log(.01)), ('neutral', 2, np.log(.01)), ('close', 0, np.log(1e-6))):
        d = {}
        for a, Q in (('P', W), ('F', W), ('R', W), ('X', W), ('A', V)): d[a] = np.array([(lambda e, x: (LG(x) - LG(e))[e > f].mean() if (e > f).any() else np.nan)(Q[t, 'EX'][1:, c].astype(float), Q[t, a][1:, c].astype(float)) for t in T])
        S[p, n] = d; q = o[f'{p} {n}'] = dict({a: ci(v) for a, v in d.items()}, **{'F - P': ci(d['F'] - d['P']), 'P - A': ci(d['P'] - d['A']), 'R - (P - A)': ci(d['R'] - d['P'] + d['A']), 'P - R': ci(d['P'] - d['R'])}); print(p, n, q)
    k = {}; [k.setdefault(x['meta']['arm'], []).append(np.mean([s[4] for s in x['st']][2:])) for x in map(json.loads, open(D + f'rs_{p}.jsonl'))]; o[f'{p} KL'] = {a: ci(np.array(k[a])) for a in 'PFRX'}; print(p, 'KL', o[f'{p} KL'])
for n in ('cue', 'neutral', 'close'): o[f'DB7 - HX1017 {n}'] = {a: ci(S['DB7', n][a] - S['HX1017', n][a]) for a in 'PFRXA'}; print('DB7 - HX1017', n, o[f'DB7 - HX1017 {n}'])
json.dump(o, open('experiments/E-0191/results/step4c.json', 'w'), indent=1)
