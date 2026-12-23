"""score191l.py PLAN...: step 7 (plan.md). c_old, c_new per head from sums pooled over texts and resets; increments of log c_old against (1 + g)^(dlag), g from gm_PLAN (other texts). Text-half bootstrap of the slope (1,000)"""
import json, sys, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'; o = {}
def cof(s): PF, PW, FF, WW, FW = (s[..., i] for i in range(5)); d = FF * WW - FW ** 2; ok = d > 1e-6 * FF * WW; d = np.where(ok, d, 1); return np.where(ok, (PF * WW - PW * FW) / d, PF / np.maximum(FF, 1e-30)), np.where(ok, (PW * FF - PF * FW) / d, np.nan)
for p in sys.argv[1:]:
    z = np.load(D + f'lf_{p}.jsonl.life.npz'); s = z['s'].astype(float).sum(0); lag = z['lag'].tolist(); s0 = z['s0'].astype(float).sum(0); m = np.load(D + f'gm_{p}.jsonl.gain.npz')['mat'].sum(0); g = m[..., 0] / m[..., 1]
    def fit(ix, full=False):
        c, w = cof(s[:, ix].sum(1)); keep = s[:, ix, ..., 2].sum(1) / s0[ix].sum(0); X, Y = [], []
        for a, b in ((16, 32), (32, 64), (64, 128)):
            i, j = lag.index(a), lag.index(b); k = (keep[j] > .01) & (g > -.2) & (c[i] > .02) & (c[j] > .02); X.append((b - a) * np.log1p(g[k])); Y.append(np.log(c[j][k] / c[i][k]))
        x, y = np.concatenate(X), np.concatenate(Y); sl = (x * y).sum() / (x * x).sum(); return (sl, np.corrcoef(x, y)[0, 1], c, w, keep, x, y, [len(v) for v in X]) if full else sl
    n = s.shape[1]; sl, r, c, w, keep, x, y, cnt = fit(np.arange(n), True); b = [fit(np.random.default_rng(i).integers(0, n, n)) for i in range(300)]; q = o[p] = dict(slope=round(sl, 3), ci=np.percentile(b, (2.5, 97.5)).round(3).tolist(), corr=round(float(r), 3), points=cnt, holds=bool(.7 <= sl <= 1.3 and r >= .8))
    for lo, hi in ((.03, .2), (.003, .03), (0, .003)): k = (-g >= lo) & (-g < hi); q[f'shrink {lo}-{hi}'] = dict(heads=int(k.sum()), c_old={l: round(float(np.nanmedian(c[i][k & (keep[i] > .01)])), 3) for i, l in enumerate(lag)}, predicted={l: round(float(np.median((1 + g[k]) ** max(l - 8, 0))), 3) for l in lag}, heads_keeping={l: int((k & (keep[i] > .01)).sum()) for i, l in enumerate(lag)}, own_keep_median={l: round(float(np.median(keep[i][k])), 4) for i, l in enumerate(lag)}, c_new={l: round(float(np.nanmedian(w[i][k])), 3) for i, l in enumerate(lag)})
    loss = {l: np.round((keep[i] * np.clip(1 - c[i], 0, 1) ** 2).mean(1), 3).tolist() for i, l in enumerate(lag) if l in (32, 128)}; q['old_content_lost_by_layer'] = loss; print('##', p); [print('  ', k, v) for k, v in q.items()]
json.dump(o, open('experiments/E-0191/results/step7.json', 'w'), indent=1)
