"""E-0157 screen (login node): usage screen157.py <stat_npz_dir> <tag> <bits.npy> [out.json]
D_h = OLS slope (per 1K tokens) of log(norm_q / norm_fp32) over checkpoints >= 2048, per trace (>= 4 points). Trace-level one-sided t test of mean D_h > 0 over traces,
bootstrap one-sided 95 % lower bound (5th percentile of 4000 trace resamples). Flag: lb95 > 0 (uncorrected, 1.645-sided); Bonferroni p < 0.05/768; BH FDR 5 %."""
import sys, json, numpy as np
from scipy import stats
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import ana157 as A
def screen(d, tag, bits, B=4000):
    a, cks, lens = A.load(d, tag); S = A.slopes(a, cks, lens)                    # [nT, 24, 32]
    used = ~np.isnan(S[:, 0, 0]); X = S[used]; n = X.shape[0]
    m = X.mean(0); se = X.std(0, ddof=1) / np.sqrt(n); t = m / np.where(se > 0, se, np.nan); p = stats.t.sf(t, n - 1)
    rs = np.random.default_rng(1); idx = rs.integers(0, n, (B, n)); bm = np.stack([X[ix].mean(0) for ix in idx]); lb = np.percentile(bm, 5, axis=0)
    flat = lambda z: z.reshape(768); p1 = np.nan_to_num(flat(p), nan=1.0)
    order = np.argsort(p1); bh = np.zeros(768, bool); thr = 0.05 * (np.arange(1, 769) / 768); ok = p1[order] <= thr
    if ok.any(): bh[order[:np.max(np.nonzero(ok)[0]) + 1]] = True
    ck = list(map(int, cks)); k2 = [k for k, c in enumerate(ck) if c >= 2048]
    de = np.nanmedian(a[:, :, :, :, 3], 0)                                        # [nck, 24, 32] median over traces of residual / ||x||
    dlast = np.array([[de[max(k for k in k2), j, h] for h in range(32)] for j in range(24)]).ravel()
    dmean = np.nanmean(de[k2], 0).ravel()
    r4 = np.nanmedian(a[:, ck.index(4096), :, :, 0] / a[:, ck.index(4096), :, :, 1], 0).ravel() if 4096 in ck else None
    res = dict(tag=tag, n_traces=int(n), ckpts=ck, D=flat(m).tolist(), lb95=flat(lb).tolist(), p=p1.tolist(), flag_unc=(flat(lb) > 0).tolist(), flag_bonf=(p1 < 0.05 / 768).tolist(), flag_bh=bh.tolist(),
               dir_err_mean_2K_16K=dmean.tolist(), ratio4096=None if r4 is None else r4.tolist(), width=bits.tolist())
    return res, a
if __name__ == '__main__':
    d, tag, bf = sys.argv[1:4]; bits = np.load(bf); res, a = screen(d, tag, bits)
    if len(sys.argv) > 4: json.dump(res, open(sys.argv[4], 'w'))
    D = np.array(res['D']); fu = np.array(res['flag_unc']); fb = np.array(res['flag_bonf']); fh = np.array(res['flag_bh']); w = bits
    print(tag, 'traces', res['n_traces'], 'flag uncorrected', int(fu.sum()), 'Bonferroni', int(fb.sum()), 'BH', int(fh.sum()), 'D>0 mean', int((D > 0).sum()))
    for nm, f in [('unc', fu), ('bonf', fb)]:
        print(nm, 'widths', {int(x): int((w[f] == x).sum()) for x in np.unique(w[f])}, 'layers', sorted({int(i // 32) for i in np.nonzero(f)[0]}))
        print(nm, 'dir err (2K-16K mean of median) flagged median', float(np.median(np.array(res['dir_err_mean_2K_16K'])[f])) if f.any() else None, 'unflagged median', float(np.median(np.array(res['dir_err_mean_2K_16K'])[~f])))
    o = np.argsort(-D)[:12]; print('top D:', [(int(i // 32), int(i % 32), int(w[i]), round(float(D[i]), 3), round(res['lb95'][i], 3)) for i in o])
    print('head 22/16', D[22 * 32 + 16], res['lb95'][22 * 32 + 16], res['p'][22 * 32 + 16], 'width', w[22 * 32 + 16])
