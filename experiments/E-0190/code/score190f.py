"""score190f.py OUT.json FILE...: KL(EX || arm) on a common forced text, by position; ratio of sums arm / HX over texts, bootstrap over texts (10,000, rng 0). st = [lp, lp(</think>), lp(im_end), entropy, kl]"""
import json, sys, numpy as np
R = {(r['meta']['text'], r['meta']['arm']): r for f in sys.argv[2:] for r in map(json.loads, open(f))}; A = ('HX', 'RSR', 'FLIP', 'BDR'); T = sorted({k[0] for k in R}); B = ((0, 256), (256, 1024), (1024, 2048), (2048, 4096), (4096, 6144)); o = {}
for t in T: assert all(R[t, a]['gen'] == R[t, 'EX']['gen'] for a in A)
X = {k: np.array(r['st'], float) for k, r in R.items()}; L = min(len(x) for x in X.values()); rng = np.random.default_rng(0)
for src in ('all', 'HX', 'EX'):
    U = [t for t in T if src == 'all' or t.endswith('_' + src)]
    if not U: continue
    ix = rng.integers(0, len(U), (10000, len(U))); o[src] = {}
    for lo, hi in B + ((0, 6144),):
        hi = min(hi, L)
        if lo >= hi: continue
        K = {a: np.array([X[t, a][lo:hi, 4].sum() for t in U]) for a in A}; e = {'HX_kl_per_token': round(float(K['HX'].mean() / (hi - lo)), 5)}
        for a in A[1:]: b = K[a][ix].sum(1) / K['HX'][ix].sum(1); e[a + '/HX'] = [round(float(v), 3) for v in (K[a].sum() / K['HX'].sum(), *np.percentile(b, (2.5, 97.5)))]
        for a in A: e['dlp_think ' + a] = round(float(np.mean([(X[t, a][lo:hi, 1] - X[t, 'EX'][lo:hi, 1]).mean() for t in U])), 3)
        o[src][f'{lo}-{hi}'] = e; print(src, f'{lo}-{hi}', e)
json.dump(o, open(sys.argv[1], 'w'), indent=1)
