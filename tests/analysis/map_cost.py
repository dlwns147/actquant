# 11-23 (cost of the one-time task map; non-verdict data only): how stable are the J_r rates if the map uses fewer items per task?
# Re-estimate the rates (same estimator as jr_rates_nv.py, families with all 21 cells) from a random fraction q of each task's items,
# 20 repeats per q; report the Spearman of the subsampled rates with the full-data rates over the resolved cells.
import os, sys, io, contextlib, numpy as np
from scipy.stats import spearmanr
src = open('tests/analysis/jr_rates_nv.py').read()
head, tail = src.split("rg = np.random.default_rng(0); B, SE, have = {}, {}, {}")
sys.argv = ['x', '--partial']
with contextlib.redirect_stdout(io.StringIO()): exec(head)
import functools
items = functools.lru_cache(maxsize=None)(items)   # read each map file once
def rates(q, seed):
    rg = np.random.default_rng(seed); B, SE = {}, {}
    for fam, (kind, ts) in FAM.items():
        F = items(kind, 0)
        if F is None or not all(t in F for t in ts): continue
        keep = {t: set(rg.permutation(sorted(F[t]))[:max(2, int(q * len(F[t])))]) for t in ts}
        B[fam], SE[fam] = {}, {}
        for r in AA[1:]:
            X = items(kind, int(r['idx']))
            if X is None or not all(t in X for t in ts): break
            D_ = [np.array([F[t][k] - X[t][k] for k in sorted(set(F[t]) & set(X[t]) & keep[t])]) for t in ts]
            B[fam][r['who']] = np.mean([d.mean() for d in D_])
            SE[fam][r['who']] = np.std([np.mean([d[rg.integers(len(d), size=len(d))].mean() for d in D_]) for _ in range(30)])
        if len(B[fam]) < 21: B.pop(fam); SE.pop(fam)
    fams = list(B); ok_ = [c for c in ok]
    agg = {f: sum(B[f][c] for c in ok_) / sum(Jg[c] for c in ok_) for f in fams}
    rf = {(f, c): (B[f][c] / Jg[c]) / agg[f] for f in fams for c in ok_}; vf = {(f, c): (SE[f][c] / Jg[c] / agg[f]) ** 2 for f in fams for c in ok_}
    inf = {c: [f for f in fams if vf[f, c] > 0] for c in ok_}; ok2 = [c for c in ok_ if inf[c]]
    r0 = {c: sum(rf[f, c] / vf[f, c] for f in inf[c]) / sum(1 / vf[f, c] for f in inf[c]) for c in ok2}
    se = {c: (1 / sum(1 / vf[f, c] for f in inf[c])) ** 0.5 for c in ok2}
    tau2 = max(np.var([r0[c] for c in ok2]) - np.mean([se[c] ** 2 for c in ok2]), 0.0)
    return {c: (1 + (r0[c] - 1) * tau2 / (tau2 + se[c] ** 2)) if c in ok2 else 1.0 for c in cells}
full = rates(1.0, 0); cs = [c for c in cells if c in ok]
print(f'{m}: full-data rates over {len(cs)} resolved cells')
for q in (0.5, 0.25, 0.1):
    rho = [spearmanr([full[c] for c in cs], [(R := rates(q, s))[c] for c in cs])[0] for s in range(1, 21)]
    print(f'  {int(100 * q):3d} % of items: Spearman with full-data rates median {np.median(rho):+.2f} [{np.percentile(rho, 10):+.2f}, {np.percentile(rho, 90):+.2f}]')
