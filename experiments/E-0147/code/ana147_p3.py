"""E-0147 p3: per-step x=TV(B,R)-TV(Bfix,R), |x|, y=TV(B,Bfix); split by payload-differs flag (B vs A hashes). Window bootstrap."""
import sys, json; sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0147/code')
import numpy as np, ana147 as A
P = 512; rng = np.random.default_rng(1473); res = {}
def boot(x, n=2000):
    x = np.asarray(x); m = rng.integers(0, len(x), (n, len(x))); b = x[m].mean(1); return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
for s in (0, 1):
    W = []; chk = []
    for w in range(32):
        R, a, b, f = (A.ld(f'{t}_s{s}', w) for t in ('R', 'A', 'B', 'Bfix'))
        assert R['ids'].shape == b['ids'].shape == f['ids'].shape == R['probs'].shape, (s, w)
        chk.append(b['ids'].shape[0])
        dB, dF, y = A.tv(b, R), A.tv(f, R), A.tv(b, f); x = dB - dF; T = len(x)
        fb = A.differs(a, b, P, T); assert not A.differs(a, f, P, T).any()
        # (R vs A sanity: same step count)
        assert len(a['ids']) == T
        W.append(dict(x=x, y=y, fb=fb))
    def agg(sel):
        rows = []
        for d in W:
            m = sel(d)
            rows.append((d['x'][m].sum(), np.abs(d['x'][m]).sum(), d['y'][m].sum(), m.sum()))
        return np.array(rows, float)
    out = dict(steps_per_window=sorted(set(chk)))
    for name, sel in (('all', lambda d: np.ones_like(d['fb'])), ('before_first_diff', lambda d: ~d['fb']), ('after_first_diff', lambda d: d['fb'])):
        r = agg(sel); ok = r[:, 3] > 0; r = r[ok]; n = r[:, 3]
        out[name] = dict(steps=int(n.sum()), windows=int(ok.sum()),
            mean_x=boot(r[:, 0] / n), mean_absx=boot(r[:, 1] / n), mean_y=boot(r[:, 2] / n),
            pooled=dict(x=float(r[:, 0].sum() / n.sum()), absx=float(r[:, 1].sum() / n.sum()), y=float(r[:, 2].sum() / n.sum())))
    res[f's{s}'] = out
json.dump(res, open('results/p3_results.json', 'w'), indent=1); print(json.dumps(res, indent=1))
