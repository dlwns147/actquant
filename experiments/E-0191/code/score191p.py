"""score191p.py: step 2c. Shift from exact of five plans on the same 32 texts (P rows), masks and bootstrap of score191s.py; against the known off-benchmark unfinished rates"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'; LG = lambda x: x - np.log1p(-np.exp(np.minimum(x, -1e-6))); U = dict(HX1017=53.0, HG7=55.2, DB7=67.5, W5E=68.8, W5S=69.2); W = {}; E = {}; KL = {}
for p in U:
    for f in ([f'rep_{p}_0', f'rep_{p}_1'] if p in ('HX1017', 'DB7') else [f'pl_{p}']):
        z = np.load(D + f + '.jsonl.tok.npz'); w = z['W']
        for r in range(len(w)):
            t, a = str(z['text'][r]), str(z['arm'][r])
            if a == 'P': W[p, t] = w[r]
            if a == 'EX': E[p, t] = w[r]
        for x in map(json.loads, open(D + f + '.jsonl')):
            if x['meta']['arm'] == 'P': KL[p, x['meta']['text']] = np.mean([s[4] for s in x['st']])
T = sorted({t for _, t in W}); assert len(T) == 32; ix = np.random.default_rng(0).integers(0, 32, (10000, 32)); ci = lambda d: [round(float(v), 3) for v in (np.nanmean(d), *np.nanpercentile(np.nanmean(d[ix], 1), (2.5, 97.5)))]
print('EX rows of different runs, max |diff| (batch size):', max(float(np.nanmax(np.abs(E[p, t] - E['DB7', t]))) for p in U for t in T)); o = {}; S = {}
for p in U:
    for n, c, f in (('cue', 1, np.log(.01)), ('neutral', 2, np.log(.01)), ('close', 0, np.log(1e-6))): S[p, n] = np.array([np.nanmean((LG(W[p, t][:, c]) - LG(E[p, t][:, c]))[E[p, t][:, c] > f]) if (E[p, t][:, c] > f).any() else np.nan for t in T])
    o[p] = dict(unfinished=U[p], KL=round(float(np.mean([KL[p, t] for t in T])), 4), entropy=ci(np.array([np.nanmean(W[p, t][3:, 6] - E[p, t][3:, 6]) for t in T])), **{n: ci(S[p, n]) for n in ('cue', 'neutral', 'close')}); print(p, o[p])
for a, b in (('DB7', 'HG7'), ('W5S', 'HG7'), ('W5E', 'HG7'), ('W5S', 'DB7'), ('HG7', 'HX1017')): o[f'{a} - {b}'] = ci(S[a, 'cue'] - S[b, 'cue']); print(f'{a} - {b} cue', o[f'{a} - {b}'])
json.dump(o, open('experiments/E-0191/results/step2c.json', 'w'), indent=1)
