"""E-0128 p3g (A): closed-form unit costs from results/p3g/pieces.npz vs measured v1 unit costs, and vs the 63 measured multi-unit plans (leave-one-out, same protocol as p3f_cpu.py B).
usage: python3 ana_p3g_a.py  -> results/p3g/ana_a.json"""
import sys, os, json, glob
import numpy as np
from scipy.stats import spearmanr
from scipy.optimize import nnls
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); R = H + '/results'
E.set_ring(H + '/code/reservation.json'); rank = E.load_rank(R + '/calib128.npz'); z = np.load(R + '/costs_v1.npz'); kvm, stm, B0 = z['kv'], z['st'], float(z['base']); pc = np.load(R + '/p3g/pieces.npz')
F, s2, mu, ab = pc['F'], pc['sig2'], pc['mu'], pc['abar']; res = {}
def tf(a, T, r2):     # sigma^2 (1-a^2T)/(1-a^2) + mu^2 ((1-a^T)/(1-a))^2 ; r2 = (mu/sigma)^2 handled by caller
    a = np.clip(a, 0, 1 - 1e-9); return (1 - a ** (2 * T)) / (1 - a ** 2), ((1 - a ** T) / (1 - a)) ** 2
def grp(M, j, g): return M[j, rank[j, g * 8:(g + 1) * 8]]
def state_pred(T, use_mu=True, use_s=True, use_F=True, ab_=None):
    out = np.zeros(96); ab_ = ab if ab_ is None else ab_
    for j in range(24):
        for g in range(4):
            a_ = grp(ab_, j, g); S2, M2 = tf(a_, T, 0); f = grp(F, j, g) if use_F else 1
            sg = grp(s2, j, g) if use_s else 1; m = grp(mu, j, g) ** 2 if use_mu else 0
            out[4 * j + g] = (f * (sg * S2 + m * M2)).sum()
    return out
W = (32, 16, 8, 6, 4, 2); base_lay = np.repeat(np.arange(24), 4); gi = np.tile(np.arange(4), 24)
def r2(X, y): b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; return 1 - e.var() / y.var()
variants = {'F*(s2*S2+mu2*M2) T16K': dict(T=16384), 'T512': dict(T=512), 'F*s2*S2 (no mu)': dict(T=16384, use_mu=False), 'F only': dict(T=16384, use_mu=False, use_s=False, ab_=np.full_like(ab, 0.0)), 'F*s2 (no time factor)': dict(T=16384, use_mu=False, ab_=np.full_like(ab, 0.0)), 'no F: s2*S2+mu2*M2': dict(T=16384, use_F=False)}
A = {}
for nm, kw in variants.items():
    pr = state_pred(**kw); A[nm] = {}
    for i, w in ((3, 6), (4, 4), (5, 2)):
        ok = stm[:, i] > 1e-7; y = np.log(stm[ok, i]); X0 = np.c_[np.ones(96), np.eye(24)[base_lay], np.eye(4)[gi][:, 1:]][ok]; lp = np.log(np.maximum(pr, 1e-30))[ok]
        A[nm][f'w{w}'] = dict(n=int(ok.sum()), spearman=float(spearmanr(pr[ok], stm[ok, i])[0]), pearson_log=float(np.corrcoef(lp, y)[0, 1]), r2_log_alone=float(r2(np.c_[np.ones(ok.sum()), lp], y)), r2_layer_rank=float(r2(X0, y)), r2_layer_rank_plus=float(r2(np.c_[X0, lp], y)))
res['A_state'] = A
# ---- KV: pred(l, K|V, b) = F_l D_l(b) rho_l(T) with F_l = FK / rho2K ; cost relative to the 4 bit base: D(b) - D(4)
FK, FV, rho2, DK, DV, rhoT = pc['FK'], pc['FV'], pc['rho2K'], pc['DK'], pc['DV'], pc['rhoT'].mean(1); kvp = np.zeros((16, 3)); kvp2 = np.zeros((16, 3))
for l in range(8):
    for k, (Fx, Dx) in enumerate(((FK, DK), (FV, DV))):
        for o in (1, 2): kvp[2 * l + k, o] = Fx[l] / rho2[l] * (Dx[l, o] - Dx[l, 0]) * rhoT[l]; kvp2[2 * l + k, o] = Fx[l] * (Dx[l, o] - Dx[l, 0])
KV = {}
for o, b in ((1, 3), (2, 2)):
    m = kvm[:, o]; KV[f'{b}bit'] = dict(spearman_full=float(spearmanr(kvp[:, o], m)[0]), spearman_noRho=float(spearmanr(kvp2[:, o], m)[0]), pearson_log=float(np.corrcoef(np.log(kvp[:, o]), np.log(np.maximum(m, 1e-9)))[0, 1]),
        spearman_layer_only=float(spearmanr(np.repeat(np.arange(8), 2), m)[0]), spearman_K_vs_V_label=float(spearmanr(np.tile([0, 1], 8), m)[0]), ratio_V_over_K_meas=float(np.median(m[1::2] / np.maximum(m[0::2], 1e-9))), ratio_V_over_K_pred=float(np.median(kvp[1::2, o] / kvp[0::2, o])))
res['A_kv'] = KV; res['rhoT_mean'] = [float(v) for v in rhoT]
# ---- calibrate kappa per width (median measured/pred) and predict plans
kap_s = {i: float(np.median(stm[:, i][state_pred(16384) > 0] / state_pred(16384)[state_pred(16384) > 0])) for i in (1, 2, 3, 4, 5)}
sp = state_pred(16384); cs = np.zeros((96, 6))
for i in range(1, 6):
    ok = stm[:, i] > 2e-6; cs[:, i] = sp * float(np.exp(np.median(np.log(stm[ok, i] / sp[ok]))))
ck = np.zeros((16, 3))
for o in (1, 2): ok = kvm[:, o] > 1e-6; ck[:, o] = kvp[:, o] * float(np.exp(np.median(np.log(kvm[ok, o] / kvp[ok, o]))))
np.savez(R + '/p3g/closed_costs.npz', kv=ck, st=cs, kv_raw_pred=kvp, st_raw_pred=sp)
X, Y, ids = [], [], []
for f in sorted(glob.glob(R + '/dp/v1/plans/fp*.json')) + sorted(glob.glob(R + '/p3b/dm_inbox/*.json')):
    p = json.load(open(f)); c = R + '/p3b/cells_v1/' + ('fp%06d' % p['idx'] if '/fp' in f else os.path.basename(f)[:-5]) + '.json'
    if not os.path.exists(c): continue
    X.append(p['x']); Y.append(json.load(open(c))['last512']); ids.append(os.path.basename(f))
X = np.array(X); Y = np.array(Y)
def units(x, kvc, stc): return np.array([kvc[u, x[u]] for u in range(16)] + [stc[u - 16, x[u]] for u in range(16, 112)])
Um = np.array([units(x, kvm, stm) for x in X]); Uc = np.array([units(x, ck, cs) for x in X])
def loo(f, p):
    t = np.zeros(len(Y))
    for i in range(len(Y)):
        m = np.arange(len(Y)) != i; b, _ = nnls(f[m, None] ** p, Y[m] - B0); t[i] = B0 + (f[i] ** p) * b[0]
    return float(np.abs(np.log(t / Y)).mean()), float(spearmanr(t, Y)[0]), float(np.exp(np.abs(np.log(t / Y)).max()))
M = {}
for nm, f in (('additive measured units', Um.sum(1)), ('additive closed-form units', Uc.sum(1)), ('0.5*(meas+closed)', 0.5 * (Um.sum(1) + Uc.sum(1)))):
    M[nm] = {f'p={p}': dict(zip(('loo_mean_abs_log', 'spearman', 'max_ratio'), loo(f, p))) for p in (1.0, 1.15)}
res['B_plans'] = M; res['n_plans'] = len(Y)
res['B_unit_level'] = dict(spearman_plan_sums_meas_vs_closed=float(spearmanr(Um.sum(1), Uc.sum(1))[0]))
json.dump(res, open(R + '/p3g/ana_a.json', 'w'), indent=1); print(json.dumps(res, indent=1))
