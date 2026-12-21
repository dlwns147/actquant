"""descriptive per-segment ratios (coordinator 12-22): X/F and (X-R)/F over window steps 1-64 vs 129-256 (and 65-128), paired bootstrap over histories"""
import json, sys, numpy as np
R = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
segs = {'1-64': (0, 64), '65-128': (64, 128), '129-256': (128, 256), 'all': (0, 256)}
out = {}
for name, (a, b) in segs.items():
    d = {}
    for k in ('F', 'X', 'R', 'Xw'):
        d[k] = np.array([np.mean(np.array(r['kl'][r['rows'].index('R0')][a:b]) - np.array(r['kl'][r['rows'].index(k)][a:b])) for r in R])
    r0 = np.array([np.mean(r['kl'][r['rows'].index('R0')][a:b]) for r in R])
    rng = np.random.default_rng(0); n = len(R); bs = []
    for _ in range(10000):
        i = rng.integers(0, n, n); bs.append((d['X'][i].mean() / d['F'][i].mean(), (d['X'][i] - d['R'][i]).mean() / d['F'][i].mean()))
    bs = np.array(bs)
    out[name] = dict(KL_R0=r0.mean(), dKL_F=d['F'].mean(), XF=d['X'].mean() / d['F'].mean(), XF_ci=np.percentile(bs[:, 0], [2.5, 97.5]).tolist(),
                     XmR_F=(d['X'] - d['R']).mean() / d['F'].mean(), XmR_F_ci=np.percentile(bs[:, 1], [2.5, 97.5]).tolist(), per_hist_XF=(d['X'] / d['F']).round(3).tolist())
    print(name, {k: (np.round(v, 4).tolist() if not isinstance(v, list) else np.round(v, 3).tolist()) for k, v in out[name].items()})
