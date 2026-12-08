# 11-30 PROXY OVER-OPTIMIZATION (GOODHART) TEST (registered PROJECT.md 11-30 17:2x): y = verdict macro(arm) - macro(knapsack) vs d = ln J(knap) - ln J(arm)
import os, sys, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
rng = np.random.default_rng(0)
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read(); g = {}
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"), g)
    Jr = {(x['dir'], str(x['idx'])): x['J'] for x in map(json.loads, open(f'save/aoe/{m}_verdict.jsonl'))}
    vm = lambda I: np.mean([np.mean([np.mean([v[0] for v in I[t].values()]) for t in ts]) for ts in g['FAM'].values()])
    KD, kf = g['A']['knapsack']; rows = []
    arms = dict(g['A']); arms['s0le'] = g['S0']
    for b in range(10):
        Ik = g['items'](KD, kf(b)); jk = Jr.get((KD, str(kf(b))))
        if Ik is None or jk is None: continue
        for nm, (Dd, fi) in arms.items():
            if nm == 'knapsack' or not os.path.exists(Dd + '/archs.csv'): continue
            I = g['items'](Dd, fi(b)); j = Jr.get((Dd, str(fi(b))))
            if I is None or j is None: continue
            ks = {t: set(I[t]) & set(Ik[t]) for t in I}
            y = np.mean([np.mean([np.mean([I[t][k][0] - Ik[t][k][0] for k in ks[t]]) for t in ts]) for ts in g['FAM'].values()])
            rows.append((b, nm, np.log(jk) - np.log(j), y))
    d = np.array([r[2] for r in rows]); y = np.array([r[3] for r in rows]); X = np.c_[d, d ** 2]
    fit = lambda idx: np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
    a, bq = fit(np.arange(len(y))); B = np.array([fit(rng.integers(0, len(y), len(y))) for _ in range(5000)])
    lo, hi = np.percentile(B[:, 1], [2.5, 97.5]); ds = -a / (2 * bq) if bq != 0 else np.nan
    s0 = [r for r in rows if r[1] == 's0le']
    print(f'== {m}: {len(rows)} arm configs vs knapsack; d range [{d.min():+.3f}, {d.max():+.3f}]; y = {a:+.2f} d {bq:+.2f} d^2, b CI [{lo:+.2f}, {hi:+.2f}], peak d* {ds:+.3f}')
    print(f'   corr(d, y) {np.corrcoef(d, y)[0, 1]:+.2f}; s0le rows: ' + ' '.join(f'b{r[0]} d {r[2]:+.3f} y {r[3]:+.2f}' for r in s0))
    for lo_, hi_ in ((-9, 0), (0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 9)):
        s = (d > lo_) & (d <= hi_)
        if s.sum(): print(f'   d in ({lo_:+.2f}, {hi_:+.2f}]: n {s.sum():3d}, mean y {y[s].mean():+.2f}')
