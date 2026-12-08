"""rbf_gpu_robust.py — keep the RBF surrogate on GPU but stop the ill-conditioning spikes.

The 2nd-stage spikes (RMSE 2-9, rho~0 at e.g. iter134) are NOT a bad predictor: the cubic-RBF
saddle system is fine to solve in float64 on CPU (rho~0.93), but the production run solves it on
cuda and cuSOLVER's LU occasionally returns garbage on the cond~1e13 matrix. This validates, on
the REAL iter134 matrix (train A[:7150] -> candidates A[7150:7200]), the fixes that keep the solve
100% on GPU:

  (1) reduced-precision solve (float32) as a stand-in for "a less-accurate solver" -> reproduces
      the spike (rho collapse, huge ||coeff||). Confirms the mechanism is the SOLVE, not the model.
  (2) a cheap RESIDUAL CHECK  ||A c - b||inf / ||b||inf  cleanly separates a good solve (~1e-12)
      from a failed one (~1e0) -> a reliable trigger.
  (3) ITERATIVE REFINEMENT reusing the float64 LU factors (O(n^2)/step, GPU-friendly) restores a
      degraded solution to machine precision in 1-2 steps.
  (4) QR (lstsq) is backward-stable and matches the good CPU solve, staying on GPU.
  (5) mild Tikhonov eta (1e-6 -> 1e-2) lowers the conditioning so even the low-precision solve is
      accurate -> belt-and-suspenders.

Run (no torch/GPU needed; numpy float32 stands in for the GPU solver's error):
    python3 tests/rbf_gpu_robust.py
"""
import os, sys, json, types, time
import numpy as np
if 'torch' not in sys.modules:
    _t = types.ModuleType('torch'); _t.Tensor = object; sys.modules['torch'] = _t
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from search_space.llama import LlamaSearchSpace
from utils.second_stage import derive_options, derive_qeft, encoding_xu
from scipy.spatial.distance import cdist
from scipy.linalg import lu_factor, lu_solve
from scipy import stats as st

W = "save/search/think/2606190355_Llama-3.1-8B-Instruct_wbits_kivi_qc0-32-64-96-128_ob23_sk8_w234kv4_gs128_r128_kd0_vd0_obj_2_5_st128_pp512/iter_200.stats"
K = "save/search/think/2606222141_Llama-3.1-8B-Instruct_eff_kvbits_kivi_think_sk8_w4kv234_gs3264128x2_128_r128_kd0to64x16_vd0to64x16_obj_0.1_5_st128_pp512/iter_200.stats"
DIR = "save/second_search/2607031648_Llama-3.1-8B-Instruct_joint_hqq_qc32_64_96_128_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0.3_dk200_st128_pp512_sk8_s0"
NTR, NTE = 7150, 7200
def P(*a): print(*a, flush=True)

wb, kvb, gs, kp, vp = derive_options(W, K); nqc, qb = derive_qeft(W, K)
cfg = json.load(open('config/llama.json'))['Llama-3.1-8B-Instruct']
ss = LlamaSearchSpace(bits={'w': wb, 'k': kvb, 'v': kvb},
    group_size={'w': 128, 'k': [list(g) for g in gs], 'v': [list(g) for g in gs]},
    pass_module={'w': [], 'k': [], 'v': []}, config=cfg, comp_obj=['wbits', 'eff_kvbits'],
    comp_obj_min=[0., 0.], comp_obj_max=[1e9, 1e9], n_token=0, k_pruning_dim=kp, v_pruning_dim=vp,
    n_qeft_column=nqc, qeft_outlier_bits=qb)
xu = encoding_xu(ss).astype(float)
A = json.load(open(f"{DIR}/iter_200.stats"))['archive']
t = time.time()
X = np.array([ss.encode(A[i][0]) for i in range(NTE)], float)
P(f"encoded {NTE} in {time.time()-t:.0f}s")
Xtr, ytr = X[:NTR], np.array([A[i][1] for i in range(NTR)])
Xte, yte = X[NTR:NTE], np.array([A[i][1] for i in range(NTR, NTE)])

active = np.where(Xtr.var(0) > 1e-9)[0]
lb = np.zeros(len(active)); ub = xu[active]; den = ub - lb; den[np.abs(den) < 2.2e-16] = 1.0
U = (Xtr[:, active] - lb) / den; V = (Xte[:, active] - lb) / den
Dtr = cdist(U, U); Ktecol = cdist(V, U)
Ptr = np.hstack([np.ones((len(U), 1)), U]); nt = Ptr.shape[1]

def build_M(eta):
    Phi = Dtr ** 3 + eta * np.eye(len(U))
    return np.vstack([np.hstack([np.zeros((nt, nt)), Ptr.T]), np.hstack([Ptr, Phi])])
b = np.concatenate([np.zeros(nt), ytr])

def predict(coeff):
    p = (Ktecol ** 3) @ coeff[nt:] + np.hstack([np.ones((len(V), 1)), V]) @ coeff[:nt]
    return p
def report(tag, coeff, M):
    res = np.abs(M @ coeff - b).max() / (np.abs(b).max() + 1e-30)
    p = predict(coeff)
    rmse = np.sqrt(((p - yte) ** 2).mean()); rho = st.spearmanr(p, yte)[0]
    P(f"  {tag:42s} rel_resid={res:9.2e}  ||c||inf={np.abs(coeff).max():8.2e}  "
      f"RMSE={rmse:7.4f}  rho={rho:6.3f}")
    return res, rho

P(f"\niter134 matrix: {build_M(1e-6).shape}, active={len(active)}  (production logged RMSE 9.38, rho 0.056)\n")

M = build_M(1e-6)
P("[eta=1e-6, the production setting]")
c64 = np.linalg.solve(M, b);                       report("(1) float64 solve  [= CPU, the good ref]", c64, M)
c32 = np.linalg.solve(M.astype(np.float32), b.astype(np.float32)).astype(np.float64)
report("(2) float32 solve  [GPU-spike proxy]", c32, M)
# (3) iterative refinement reusing ONE float64 LU factorization, starting from the degraded soln
lu, piv = lu_factor(M)
c = c32.copy()
for it in range(1, 3):
    c = c + lu_solve((lu, piv), b - M @ c)
    report(f"(3) + iter-refine step {it} (reuse LU)", c, M)
# (4) QR / least-squares (backward stable)
cqr = np.linalg.lstsq(M, b, rcond=None)[0];        report("(4) lstsq (QR, stays on GPU)", cqr, M)

P("\n[eta=1e-2, mild Tikhonov — lowers conditioning]")
M2 = build_M(1e-2)
report("(5a) float64 solve", np.linalg.solve(M2, b), M2)
c32b = np.linalg.solve(M2.astype(np.float32), b.astype(np.float32)).astype(np.float64)
report("(5b) float32 solve [low-prec now safe?]", c32b, M2)
P("\nnote: float32 here stands in for cuSOLVER's error on the cond~1e13 matrix; on the real GPU the\n"
  "factorization is float64, so refinement (3) reuses float64 LU and recovers CPU-quality accuracy.")
