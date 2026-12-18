"""E-0157 p1 analysis (login node, numpy only). usage: ana157.py <stat_dir> <cell tag> [ref tag F32] -> json
D_h per trace = OLS slope of log(norm_q/norm_fp32) vs log2? -> vs token count in units of 1K? We use slope per 1K tokens over checkpoints 2048..16384 (>= 4 points, trace must reach >= 6144)."""
import sys, json, numpy as np
def load(d, tag):
    z = np.load(f'{d}/stat_{tag}.npz'); key = z['key']; val = z['val']
    nT = len(z['lens']); cks = sorted(set(key[:, 1])); L = 24
    A = np.full((nT, len(cks), L, 32, 5), np.nan); ci = {c: k for k, c in enumerate(cks)}
    for (i, rel, j), v in zip(key, val): A[i, ci[rel], j] = v
    return A, cks, z['lens']
def slopes(A, cks, lens, lo=2048, minpts=4):
    """per trace, per head: slope of log(nx/ny) vs t (per 1K tokens). -> [nT, 24, 32] (nan if < minpts points)"""
    cks = np.array(cks); m = cks >= lo; t = cks[m] / 1024.0
    Am = A[:, m]; y = np.log(Am[..., 0] / Am[..., 1])           # [nT, nck, L, H]
    out = np.full((A.shape[0], 24, 32), np.nan)
    for i in range(A.shape[0]):
        ok = ~np.isnan(y[i, :, 0, 0])
        if ok.sum() < minpts: continue
        tt = t[ok]; tc = tt - tt.mean(); yy = y[i, ok]
        out[i] = (tc[:, None, None] * (yy - yy.mean(0))).sum(0) / (tc ** 2).sum()
    return out
def ci(x, B=2000, seed=0):
    """x [n_traces] -> mean, bootstrap 95% interval over traces, one-sided 95% lower bound (5th percentile), t lower bound"""
    x = x[~np.isnan(x)]; n = len(x); rs = np.random.default_rng(seed)
    bm = x[rs.integers(0, n, (B, n))].mean(1)
    return float(x.mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5)), float(np.percentile(bm, 5)), n
if __name__ == '__main__':
    d, tag = sys.argv[1:3]; A, cks, lens = load(d, tag); S = slopes(A, cks, lens)
    print(tag, 'checkpoints', cks, 'traces used', int((~np.isnan(S[:, 0, 0])).sum()))
    j, h = 22, 16
    print('head 22/16 slope per 1K tokens: ', ci(S[:, j, h]))
    for k, c in enumerate(cks): print(c, 'ratio nq/nfp median', float(np.nanmedian(A[:, k, j, h, 0] / A[:, k, j, h, 1])), 'dir err (res/nx) median', float(np.nanmedian(A[:, k, j, h, 3])))
