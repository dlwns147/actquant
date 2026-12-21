"""E-0186 frozen swamping / stagnation check (definitions + pass rule frozen in log.md before the probe output).
usage: stag186.py PROBE.jsonl [...]"""
import json, sys, math
import numpy as np


def rank(x):
    o = np.argsort(x, kind='mergesort'); r = np.empty(len(x)); r[o] = np.arange(len(x)); xs = x[o]
    i = 0
    while i < len(x):           # average ranks for ties
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2; i = j + 1
    return r


def spearman(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1])


for f in sys.argv[1:]:
    r = json.loads(open(f).readline()); k = {x: i for i, x in enumerate(r['probe_keys'])}
    P = np.array(r['probe']); n = P[..., k['n']]
    rm = (P[..., k['r_med']] / n).ravel(); a = (P[..., k['a']] / n).ravel(); e2 = P[..., k['e2']].ravel(); e = e2 / e2.sum()
    fb = (P[..., k['frac_below_half']] / n).ravel(); rb = (P[..., k['row_bias']] / n).ravel()
    z = np.where(rm < 0.5, 1.0 / np.clip(1 - a, 1e-9, None), 0.0)
    N = len(z); m = math.ceil(0.1 * N)
    order = np.lexsort((rm, -z))            # z descending, ties by smaller r
    top = order[:m]; share = float(e[top].sum()); rho = spearman(z, e)
    ok = rho > 0.5 and share > 0.5
    print(f"{f}: bits {r['bits']} KL(EX||R0) {r['kl_mean']['R0']:.4f} heads {N}  Spearman(z, e) {rho:.3f}  top-10% ({m}) by z carry {share:.3f} of residual energy  -> {'PASS' if ok else 'FAIL'}")
    print(f"   heads with r<0.5: {int((rm < 0.5).sum())} ({(rm < 0.5).mean():.2f}); r_h quantiles {np.round(np.quantile(rm, [.1, .5, .9]), 3)}; a_h quantiles {np.round(np.quantile(a, [.1, .5, .9, .99]), 4)}")
    print(f"   frac entries |W|<0.5 step quantiles {np.round(np.quantile(fb, [.1, .5, .9]), 3)}; row-mean (bias) energy share of E quantiles {np.round(np.quantile(rb, [.1, .5, .9]), 3)}")
    # descriptive companions (no decision)
    print(f"   Spearman(e, a) {spearman(a, e):.3f}  Spearman(e, 1/(1-a)) {spearman(1 / np.clip(1 - a, 1e-9, None), e):.3f}  Spearman(e, -r) {spearman(-rm, e):.3f}  Spearman(e, frac<0.5) {spearman(fb, e):.3f}")
    top10e = np.argsort(-e)[:m]
    print(f"   top-10 % heads by residual energy carry {e[top10e].sum():.3f}; their median r {np.median(rm[top10e]):.3f}, median a {np.median(a[top10e]):.4f}; by layer share {np.round(e.reshape(P.shape[0], -1).sum(1), 3).tolist()}")
