"""gp_predict_fast (tests/elite_search.py) == sklearn GaussianProcessRegressor.predict(return_std=True) for the BO's
kernel, on a fitted 3000-point 4-feature GP and 200k query points; plus timing of both paths.
    python tests/test_gp_predict_fast.py"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from tests.elite_search import gp_predict_fast
rng = np.random.default_rng(0)
X = rng.uniform(0, 1, (3000, 4)) * [3, 2, 4, 3]; y = np.log(0.3 + np.sin(X).sum(1) ** 2) + rng.normal(0, 0.02, 3000)
gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=[1.0] * 4, nu=2.5) + WhiteKernel(1e-3),
                              normalize_y=True, n_restarts_optimizer=0, random_state=0).fit(X, y)
Q = rng.uniform(0, 1, (200000, 4)) * [3, 2, 4, 3]
t0 = time.time(); mu0 = np.empty(len(Q)); sd0 = np.empty(len(Q))
for s in range(0, len(Q), 50000): mu0[s:s + 50000], sd0[s:s + 50000] = gp.predict(Q[s:s + 50000], return_std=True)
t1 = time.time(); mu1, sd1 = gp_predict_fast(gp, Q); t2 = time.time()
print(f'kernel {gp.kernel_}')
print(f'sklearn {t1 - t0:.1f}s   fast {t2 - t1:.1f}s   max|dmu| {np.abs(mu0 - mu1).max():.2e}   max|dsd| {np.abs(sd0 - sd1).max():.2e}   '
      f'rel sd {np.abs(sd0 - sd1).max() / sd0.mean():.2e}')
assert np.abs(mu0 - mu1).max() < 1e-6 and np.abs(sd0 - sd1).max() < 1e-6 * max(1, sd0.max()) * 10, 'mismatch'
print('[test] OK')
