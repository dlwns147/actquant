"""score191i.py: step 4b (plan.md). Shift from EX (cue, neutral, closing log-odds; masks of score191s.py) of P and of the exact row with only the gain (G), stay (B), mean (M) or all three (A) parts added at every write; text bootstrap 10,000 rng 0. Rule: a part HOLDS if it gives >= half of P's cue shift in both plans with CI off 0. Also KL(EX, .) from the ordinary record and share of P's shift (ratio of means)"""
import json, sys, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'; LG = lambda x: x - np.log1p(-np.exp(np.minimum(x, -1e-6))); o = {}; PL = sys.argv[1:] or ['DB7', 'HX1017']; AR = ('P', 'G', 'B', 'M', 'A')
B = np.random.default_rng(0).integers(0, 16, (10000, 16)); ci = lambda d: [round(float(v), 4) for v in (np.nanmean(d), *np.nanpercentile(np.nanmean(d[B], 1), (2.5, 97.5)))]
for p in PL:
    z = np.load(D + f'in_{p}.jsonl.tok.npz'); W = {(str(t), str(a)): w for t, a, w in zip(z['text'], z['arm'], z['W'])}; T = sorted({t for t, _ in W}); assert len(T) == 16 and not np.isnan(z['W'][:, 1:, 0]).any()
    for n, c, f in (('cue', 1, np.log(.01)), ('neutral', 2, np.log(.01)), ('close', 0, np.log(1e-6)), ('entropy', 6, None)):
        g = LG if f is not None else (lambda x: x); d = {a: [] for a in AR}
        for t in T:
            e = W[t, 'EX'][1:, c].astype(float); m = e > f if f is not None else np.ones(len(e), bool)
            for a in AR: d[a].append((g(W[t, a][1:, c].astype(float)) - g(e))[m].mean() if m.any() else np.nan)
        d = {a: np.array(v) for a, v in d.items()}; q = {a: ci(v) for a, v in d.items()}; q['share of P'] = {a: [round(float(v), 2) for v in (np.nanmean(d[a]) / np.nanmean(d['P']), *np.percentile(np.nanmean(d[a][B], 1) / np.nanmean(d['P'][B], 1), (2.5, 97.5)))] for a in AR[1:]}
        q['P - A'] = ci(d['P'] - d['A']); q['corr with P over texts'] = {a: round(float(np.corrcoef(d[a], d['P'])[0, 1]), 2) for a in AR[1:]}; o[f'{p} {n}'] = q; print(p, n, q)
for p in PL:
    k = {}; [k.setdefault(x['meta']['arm'], []).append(np.mean([s[4] for s in x['st']][2:])) for x in map(json.loads, open(D + f'in_{p}.jsonl'))]; o[f'{p} KL'] = {a: ci(np.array(k[a])) for a in AR}; print(p, 'KL', o[f'{p} KL'])
json.dump(o, open('experiments/E-0191/results/step4b%s.json' % ('_' + '_'.join(PL) if sys.argv[1:] else ''), 'w'), indent=1)
