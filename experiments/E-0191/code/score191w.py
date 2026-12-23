"""score191w.py: step 2b (plan.md). Shift of cue / neutral / closing log-odds from EX in windows after the switch at token 2,048; 2 x 2 history x later writes; text bootstrap 10,000 rng 0; masks as score191s.py (EX log p > .01, closing > 1e-6)"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'; LG = lambda x: x - np.log1p(-np.exp(np.minimum(x, -1e-6))); o = {}; Z = {}; A = ('EXp', 'EXq', 'Ps', 'P'); T0 = 2048
def ci(d): b = np.random.default_rng(0).integers(0, len(d), (10000, len(d))); return [round(float(v), 4) for v in (np.nanmean(d), *np.nanpercentile(np.nanmean(d[b], 1), (2.5, 97.5)))]
for p in ('DB7', 'HX1017'):
    W = {}
    for i in (0, 1):
        z = np.load(D + f'sw_{p}_{i}.jsonl.tok.npz'); w = z['W']
        for r in range(len(w)): W[str(z['text'][r]), str(z['arm'][r])] = w[r]
    T = sorted({t for t, _ in W}); assert len(T) == 32; same = lambda a, b: max(float(np.nanmax(np.abs(W[t, a][1:T0] - W[t, b][1:T0]))) for t in T); print('##', p, 'before the switch, max |diff|: EXp-EX', same('EXp', 'EX'), 'EXq-EX', same('EXq', 'EX'), 'Ps-P', same('Ps', 'P'))
    for n, c, f in (('cue', 1, np.log(.01)), ('neutral', 2, np.log(.01)), ('close', 0, np.log(1e-6)), ('entropy', 6, None)):
        for lo, hi in ((0, 512), (512, 1024), (1024, 2048)):
            s = slice(T0 + 1 + lo, T0 + 1 + hi); g = (lambda x: x) if f is None else LG; d = {a: [] for a in A}
            for t in T:
                m = np.ones(len(W[t, 'EX'][s]), bool) if f is None else W[t, 'EX'][s, c] > f
                for a in A: d[a].append(np.mean((g(W[t, a][s, c]) - g(W[t, 'EX'][s, c]))[m]) if m.any() else np.nan)
            d = {a: np.array(v) for a, v in d.items()}; q = dict({a: ci(v) for a, v in d.items()}, later=ci(((d['EXq'] - d['EXp']) + (d['P'] - d['Ps'])) / 2), history=ci(((d['Ps'] - d['EXp']) + (d['P'] - d['EXq'])) / 2), interaction=ci(d['P'] - d['Ps'] - d['EXq'] + d['EXp'])); o[f'{p} {n} {lo}-{hi}'] = q; print(f'{p} {n} {lo}-{hi}', q)
json.dump(o, open('experiments/E-0191/results/step2b.json', 'w'), indent=1)
