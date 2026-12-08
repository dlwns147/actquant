# 11-27 (zero GPU) PRICE-MATCHED METRIC, cross-benchmark transfer. price_by_bench showed: J (gov 4K) prices MLP W +0.36 / attention W
# +0.15, short generic text prices MLP W only (+0.80), J at 16K prices attention W +0.46 / MLP W +0.01 -- the latter matches RULER (+0.23 /
# -0.10) and LongBench-E (+0.40 / +0.12). Candidate metric = linear combination of benchmark-agnostic readings (-ln J 4K, -ln J 16K,
# -ln root J 16K, -entropy gap) whose weights are fitted on ONE calibration benchmark and judged on the OTHER (RULER -> LBE, LBE -> RULER),
# with held-out configs (2-fold, 200 splits incl. config bootstrap). Transfer across benchmarks guards against fitting one task's noise.
import numpy as np
src = open('tests/analysis/price_by_bench.py').read(); exec(src[:src.index("def oc(")])
sm = open('tests/analysis/stack_mf.py').read(); exec(sm[sm.index('def agree'):sm.index('def crossfit')])
F = {'J4K': Y['negJ'], 'J16K': Y['negJ_gov16k'], 'rootJ16K': Y['negrootJ_gov16k'], 'dH': Y['negdH']}
sets = {'J4K + J16K': ['J4K', 'J16K'], 'J4K + rootJ16K': ['J4K', 'rootJ16K'], 'J4K + dH': ['J4K', 'dH'], 'all four': ['J4K', 'J16K', 'rootJ16K', 'dH']}
rg = np.random.default_rng(1)
print(f'== Qwen3 {n} configs: held-out pair agreement of the fitted combination minus raw J (4K) [2.5, 97.5 % over 200 splits]')
for tr_t, te_t in (('RULER', 'LBE'), ('LBE', 'RULER'), ('RULER', 'RULER'), ('LBE', 'LBE')):
    ytr, yte = Y[tr_t], Y[te_t]; dyte = yte[A] - yte[B]; line = f'  fit {tr_t:5s} -> judge {te_t:5s}:'
    for nm, ks in sets.items():
        X_ = np.column_stack([F[k] for k in ks] + [M, M ** 2]); d_ = []
        for t in range(200):
            u = np.bincount(rg.integers(n, size=n) if t else np.arange(n), minlength=n); half = rg.random(n) < 0.5
            for h in (half, ~half):
                tr = np.flatnonzero(~h & (u > 0)); te = h & (u > 0); k_ = te[A] & te[B]
                if len(tr) < 20 or k_.sum() < 10: continue
                trr = np.repeat(tr, u[tr]); b_ = fit(X_[trr], ytr[trr], ridge_cv(X_[trr], ytr[trr], np.logspace(-3, 3, 13), rng=rg)); w = (u[A] * u[B])[k_].astype(float)
                d_.append(agree(dyte[k_], (X_[A[k_]] - X_[B[k_]]) @ b_[1:], w) - agree(dyte[k_], F['J4K'][A[k_]] - F['J4K'][B[k_]], w))
        line += f' | {nm} {np.median(d_):+.3f} [{np.percentile(d_, 2.5):+.3f}, {np.percentile(d_, 97.5):+.3f}]'
    print(line)
