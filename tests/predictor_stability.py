"""predictor_stability.py — why the 2nd-stage RBF predictor "leaps" (RMSE/rho spikes)
and which predictor stops it.

Faithful walk-forward replay of the exact search trajectory: the joint archive stored in
iter_200.stats is append-ordered (DOE first, then each iter's measured candidates in
chronological order), so training on A[:n] and predicting the NEXT unseen batch A[n:n+B]
is precisely what second_search.py does each iter — a[:n] = archive-at-start-of-iter,
A[n:n+B] = that iter's fresh candidates. get_correlation there mixes a_pred (train) + c_pred
(this batch); the spikes come from c_pred, so we score each predictor on the held-out batch.

Baseline = the production surrogate: cubic RBF, exact interpolation, eta=1e-6, ALL varying
dims active (predictor/rbf.py + second_search._fit_predictor). We compare cheap, torch-free
alternatives that a fix could switch to. torch-backed rbf/ard_gp/mlp can't import outside the
container, so RBF is the validated numpy replica of predictor/rbf.py and ARD-GP is a sklearn
Matern-GP proxy (per-dim lengthscales + a WhiteKernel noise term — the property that matters).

Run (no GPU/torch needed):
    python3 tests/predictor_stability.py --run qeft
    python3 tests/predictor_stability.py --run nonqeft
"""
import os, sys, json, types, time, argparse
import numpy as np

# torch is only needed at import-time of utils.func / the torch-backed predictors; the pieces
# we use (ss.encode, derive_*, sklearn/scipy models, the numpy RBF replica) are torch-free.
if 'torch' not in sys.modules:
    _t = types.ModuleType('torch'); _t.Tensor = object; sys.modules['torch'] = _t
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

from search_space.llama import LlamaSearchSpace
from utils.second_stage import derive_options, derive_qeft, encoding_xu
from scipy.spatial.distance import cdist
from scipy import stats as st

RUNS = {
 'qeft': dict(
   W="save/search/think/2606190355_Llama-3.1-8B-Instruct_wbits_kivi_qc0-32-64-96-128_ob23_sk8_w234kv4_gs128_r128_kd0_vd0_obj_2_5_st128_pp512/iter_200.stats",
   K="save/search/think/2606222141_Llama-3.1-8B-Instruct_eff_kvbits_kivi_think_sk8_w4kv234_gs3264128x2_128_r128_kd0to64x16_vd0to64x16_obj_0.1_5_st128_pp512/iter_200.stats",
   DIR="save/second_search/2607031648_Llama-3.1-8B-Instruct_joint_hqq_qc32_64_96_128_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0.3_dk200_st128_pp512_sk8_s0"),
 'nonqeft': dict(
   W="save/search/think/2606302046_Llama-3.1-8B-Instruct_wbits_kivi_sk8_w234kv4_gs128_r128_kd0_vd0_obj_2_5_st128_pp512/iter_200.stats",
   K="save/search/think/2606302047_Llama-3.1-8B-Instruct_eff_kvbits_kivi_think_sk8_w4kv234_gs3264128x2_128_r128_kd0to64x16_vd0to64x16_obj_0.1_5_st128_pp512/iter_200.stats",
   DIR="save/second_search/2607031648_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0.3_dk200_st128_pp512_sk8_s0"),
}

def P(*a): print(*a, flush=True)

def build_ss(W, K):
    wb, kvb, gs, kp, vp = derive_options(W, K); nqc, qb = derive_qeft(W, K)
    cfg = json.load(open('config/llama.json'))['Llama-3.1-8B-Instruct']
    ss = LlamaSearchSpace(bits={'w': wb, 'k': kvb, 'v': kvb},
        group_size={'w': 128, 'k': [list(g) for g in gs], 'v': [list(g) for g in gs]},
        pass_module={'w': [], 'k': [], 'v': []}, config=cfg, comp_obj=['wbits', 'eff_kvbits'],
        comp_obj_min=[0., 0.], comp_obj_max=[1e9, 1e9], n_token=0, k_pruning_dim=kp, v_pruning_dim=vp,
        n_qeft_column=nqc, qeft_outlier_bits=qb)
    return ss, encoding_xu(ss).astype(float), (qb is not None)

# ---------- numpy replica of predictor/rbf.py (validated: reproduces the logged fit) ----------
def rbf_fit_predict(Xtr, ytr, Xte, xu, kernel='cubic', eta=1e-6, cap=None, sqrt_y=False):
    var = Xtr.var(0); active = np.where(var > 1e-9)[0]
    if cap is not None and len(active) > cap:                 # keep highest-variance dims
        active = np.sort(active[np.argsort(-var[active])][:cap])
    lb = np.zeros(len(active)); ub = xu[active]; den = ub - lb; den[np.abs(den) < 2.2e-16] = 1.0
    U = (Xtr[:, active] - lb) / den
    y = np.sqrt(np.clip(ytr, 0, None)) if sqrt_y else ytr.copy()
    D = cdist(U, U)
    if kernel == 'cubic': Phi = D ** 3
    elif kernel == 'linear': Phi = D
    elif kernel == 'tps':
        d = np.clip(D, np.finfo(float).eps, None); Phi = d ** 2 * np.log(d)
    Phi = Phi + eta * np.eye(len(U))
    Pm = np.hstack([np.ones((len(U), 1)), U]); nt = Pm.shape[1]
    M = np.vstack([np.hstack([np.zeros((nt, nt)), Pm.T]), np.hstack([Pm, Phi])])
    try:
        coeff = np.linalg.solve(M, np.concatenate([np.zeros(nt), y]))
    except np.linalg.LinAlgError:
        coeff = np.linalg.lstsq(M, np.concatenate([np.zeros(nt), y]), rcond=None)[0]
    Vt = (Xte[:, active] - lb) / den
    kk = cdist(Vt, U)
    if kernel == 'cubic': kk = kk ** 3
    elif kernel == 'tps':
        kk = np.clip(kk, np.finfo(float).eps, None); kk = kk ** 2 * np.log(kk)
    pred = kk @ coeff[nt:] + np.hstack([np.ones((len(Vt), 1)), Vt]) @ coeff[:nt]
    if sqrt_y: pred = pred ** 2
    return pred, float(np.abs(coeff).max())

def top_dims(Xtr, cap):
    var = Xtr.var(0); active = np.where(var > 1e-9)[0]
    if cap is not None and len(active) > cap:
        active = np.sort(active[np.argsort(-var[active])][:cap])
    return active

def sklearn_gp(Xtr, ytr, Xte, xu, alpha=1e-3, ard=False, sub=1800):
    # ARD-GP proxy for the container's torch ard_gp. The property that stops the "leaping" is the
    # WhiteKernel + alpha NOISE term (GP smooths instead of interpolating exactly). ard=True learns
    # per-dim lengthscales but the L-BFGS over 352 of them is slow; ard=False (isotropic, optimizer
    # fits 3 hyperparams) is the fast, representative case. O(n^3) fit -> train subsampled to `sub`.
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
    active = top_dims(Xtr, 64)                                # cap dims: ARD/O(n^3) tractable
    lb = np.zeros(len(active)); ub = xu[active]; den = ub - lb; den[np.abs(den) < 2.2e-16] = 1.0
    U = (Xtr[:, active] - lb) / den; V = (Xte[:, active] - lb) / den; y = ytr.copy()
    if len(U) > sub:
        idx = np.random.RandomState(0).choice(len(U), sub, replace=False); U = U[idx]; y = y[idx]
    ls = np.ones(U.shape[1]) if ard else 1.0
    opt = None if ard else 'fmin_l_bfgs_b'                    # ard: fix lengthscales (opt too slow)
    k = C(1.0) * Matern(length_scale=ls, nu=1.5) + WhiteKernel(1e-3)
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, alpha=alpha,
                                  optimizer=opt, n_restarts_optimizer=0)
    gp.fit(U, y)
    return gp.predict(V), float('nan')

def repo_model(name, Xtr, ytr, Xte):
    # BADD-quad basis = K(K-1)/2 pairwise interactions; GAM interactions = O(K^2) too. Both are
    # intractable at K=352 (61k+ cols) -> feed the top-64 variance dims (the realistic config).
    act = top_dims(Xtr, 64); Xtr, Xte = Xtr[:, act], Xte[:, act]
    if name == 'badd_quad':
        from predictor.badd_quad import BayesianAdditiveQuadratic as M; m = M(alpha=1e-3)
    elif name == 'gam':
        from predictor.gam import MonotoneGAM as M; m = M(n_knots=6, with_interactions=True)
    elif name == 'carts':
        from predictor.carts import CART as M; m = M(n_tree=50)
    m.fit(Xtr, ytr)
    return np.asarray(m.predict(Xte)).ravel(), float('nan')

def score(pred, true):
    pred = np.asarray(pred).ravel(); true = np.asarray(true).ravel()
    rmse = float(np.sqrt(((pred - true) ** 2).mean()))
    rho = float(st.spearmanr(pred, true)[0]) if len(pred) > 2 else float('nan')
    return rmse, rho, float(np.abs(pred - true).max())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='qeft', choices=list(RUNS))
    ap.add_argument('--batch', type=int, default=50)
    # default = train prefixes at the START of the logged spike iters (n=500+(it-1)*50, batch=50 =
    # that iter's fresh candidates). QEFT spikes: iter24/134/160/173. Plus 2 calm iters as controls.
    ap.add_argument('--windows', type=int, nargs='+',
                    default=[1650, 7150, 8450, 9100, 7100, 7450])
    ap.add_argument('--models', nargs='+', default=[
        'rbf_cubic_e1e-6', 'rbf_cubic_e1e-3', 'rbf_cubic_e1e-2', 'rbf_linear', 'rbf_tps',
        'sqrty_rbf_cubic', 'rbf_cubic_cap64', 'badd_quad', 'gam', 'carts', 'gp_iso', 'gp_ard'])
    args = ap.parse_args()
    r = RUNS[args.run]
    P(f"==== run={args.run} ====")
    ss, xu, is_qeft = build_ss(r['W'], r['K'])
    A = json.load(open(f"{r['DIR']}/iter_200.stats"))['archive']
    N = len(A); P(f"qeft={is_qeft}  archive N={N}  n_var={len(xu)}")
    t = time.time()
    X = np.array([ss.encode(a[0]) for a in A], float)
    y = np.array([a[1] for a in A])
    P(f"encoded {N} in {time.time()-t:.0f}s  |  batch={args.batch}  windows(train prefix)={args.windows}\n")

    def run_model(name, Xtr, ytr, Xte):
        if name.startswith('rbf_') or name.startswith('sqrty_rbf'):
            sq = name.startswith('sqrty_')
            ker = 'linear' if 'linear' in name else ('tps' if 'tps' in name else 'cubic')
            eta = 1e-2 if 'e1e-2' in name else (1e-3 if 'e1e-3' in name else 1e-6)
            cap = 64 if 'cap64' in name else None
            return rbf_fit_predict(Xtr, ytr, Xte, xu, kernel=ker, eta=eta, cap=cap, sqrt_y=sq)
        if name == 'gp_iso':  return sklearn_gp(Xtr, ytr, Xte, xu, alpha=1e-3, ard=False)
        if name == 'gp_ard':  return sklearn_gp(Xtr, ytr, Xte, xu, alpha=1e-3, ard=True)
        return repo_model(name, Xtr, ytr, Xte)

    res = {m: [] for m in args.models}
    coefmax = {m: [] for m in args.models}
    for n in args.windows:
        if n + args.batch > N: continue
        Xtr, ytr = X[:n], y[:n]; Xte, yte = X[n:n+args.batch], y[n:n+args.batch]
        P(f"-- window train A[:{n}] -> test A[{n}:{n+args.batch}]  (true loss [{yte.min():.3f},{yte.max():.3f}]) --")
        for m in args.models:
            t = time.time()
            try:
                pred, cmax = run_model(m, Xtr, ytr, Xte)
                rmse, rho, werr = score(pred, yte)
                res[m].append((rmse, rho, werr)); coefmax[m].append(cmax)
                flag = '  <== SPIKE' if rho < 0.5 or rmse > 0.3 else ''
                P(f"   {m:18s} RMSE={rmse:7.4f} rho={rho:6.3f} worst|err|={werr:6.3f}"
                  f" {'||c||inf=%.1e'%cmax if cmax==cmax else '':>14s} ({time.time()-t:4.0f}s){flag}")
            except Exception as e:
                P(f"   {m:18s} FAILED {type(e).__name__}: {e}")
        P("")

    P("================ SUMMARY (across windows) ================")
    P(f"{'model':18s} {'medRMSE':>8s} {'maxRMSE':>8s} {'minRho':>7s} {'#rho<.5':>7s} {'medWerr':>8s} {'max||c||':>9s}")
    for m in args.models:
        v = np.array(res[m])
        if not len(v): P(f"{m:18s}  (no windows)"); continue
        cm = np.array(coefmax[m]); cm = cm[~np.isnan(cm)]
        P(f"{m:18s} {np.median(v[:,0]):8.4f} {v[:,0].max():8.4f} {v[:,1].min():7.3f}"
          f" {int((v[:,1]<0.5).sum()):7d} {np.median(v[:,2]):8.3f} {(cm.max() if len(cm) else float('nan')):9.1e}")

if __name__ == '__main__':
    main()
