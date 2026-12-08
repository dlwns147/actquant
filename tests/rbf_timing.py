"""rbf_timing.py — RBF train(solve)/predict timing, and the cost of the GPU-robust fix.

Measures, at growing archive sizes N (CPU float64, numpy/scipy — the same LAPACK the CPU path uses),
the three pieces of predictor/rbf.py:
  * TRAIN = build the (N+ntail) saddle system + solve it.  This is the O(N^3) cost.
    - LU  : np.linalg.solve                 (what rbf.py does now)
    - QR  : np.linalg.lstsq  (backward-stable; the recommended GPU-robust replacement)
    - refine: LU factor once + k residual-correction steps (reuse factors; O(N^2)/step)
  * PREDICT = kernel row-block @ coeff for a 50-candidate batch (the per-iter query cost).
Compare against the production GPU predictor_time (min 1.25 / median 13.6 / max 25.7 s per iter,
which also includes the CPU encode) to see the CPU<->GPU gap and the QR/refine overhead.

Uses random genomes in the joint search space (timing is size/kernel driven, not data driven), so
no archive load is needed. Run:  python3 tests/rbf_timing.py
"""
import os, sys, json, types, time
import numpy as np
if 'torch' not in sys.modules:
    _t = types.ModuleType('torch'); _t.Tensor = object; sys.modules['torch'] = _t
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from scipy.spatial.distance import cdist
from scipy.linalg import lu_factor, lu_solve

def P(*a): print(*a, flush=True)
rng = np.random.RandomState(0)
D_ACTIVE = 352          # all-varying dims, as in the real 2nd-stage QEFT run
BATCH = 50              # n_iter candidates predicted per iteration
SIZES = [2000, 4000, 6000, 8000, 10000]

def timeit(fn, reps=1):
    t = time.time()
    for _ in range(reps): out = fn()
    return (time.time() - t) / reps, out

P(f"CPU float64 RBF timing (cubic kernel, d_active={D_ACTIVE}, predict batch={BATCH})")
P(f"{'N':>6} | {'build':>7} {'LU solve':>9} {'QR lstsq':>9} {'LUfac+2ref':>10} | {'predict50':>9}")
for N in SIZES:
    U = rng.rand(N, D_ACTIVE)                      # unit-box points
    V = rng.rand(BATCH, D_ACTIVE)
    y = rng.rand(N)
    nt = D_ACTIVE + 1
    tb, _ = timeit(lambda: cdist(U, U))
    D = cdist(U, U)
    def build():
        Phi = D ** 3 + 1e-6 * np.eye(N)
        Pm = np.hstack([np.ones((N, 1)), U])
        M = np.vstack([np.hstack([np.zeros((nt, nt)), Pm.T]), np.hstack([Pm, Phi])])
        return M
    tbuild, M = timeit(build)
    b = np.concatenate([np.zeros(nt), y])
    t_lu, c_lu = timeit(lambda: np.linalg.solve(M, b))
    t_qr, _ = timeit(lambda: np.linalg.lstsq(M, b, rcond=None)[0])
    def lu_refine():
        lu, piv = lu_factor(M); c = lu_solve((lu, piv), b)
        for _ in range(2): c = c + lu_solve((lu, piv), b - M @ c)
        return c
    t_ref, _ = timeit(lu_refine)
    Kte = cdist(V, U)
    def predict():
        return (Kte ** 3) @ c_lu[nt:] + np.hstack([np.ones((BATCH, 1)), V]) @ c_lu[:nt]
    t_pred, _ = timeit(predict, reps=5)
    P(f"{N:>6} | {tbuild+tb:7.2f} {t_lu:9.2f} {t_qr:9.2f} {t_ref:10.2f} | {t_pred*1000:8.1f}ms")

P("\nrefine step overhead vs LU solve = O(N^2)/O(N^3) -> shrinks with N; predict is O(N*batch)=ms.")
P("Production GPU predictor_time (encode+fit+predict, per iter): min 1.25 / median 13.6 / max 25.7 s.")
