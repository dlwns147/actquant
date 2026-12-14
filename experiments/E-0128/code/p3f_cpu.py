"""E-0128 p3f CPU analyses. (A) p3c closed-form state-head cost vs measured v1 unit costs, with the pieces that need a GPU 2K pass (sigma, mu, F_h) set to proxies;
(B) CPU proxy of p3d: fit depth-band weights w_b and an exponent on the 63 measured multi-unit plans (34 fp + 29 dm) from the unit costs, leave-one-out vs the additive model.
usage: python3 p3f_cpu.py <abar.npz> <outdir>"""
import sys, os, json, glob
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E, dp128 as D, dpprop128 as P
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); R = H + '/results'; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
E.set_ring(H + '/code/reservation.json'); rank = E.load_rank(R + '/calib128.npz'); z = np.load(R + '/costs_v1.npz'); kv, st = z['kv'], z['st']; ab = np.load(sys.argv[1])['abar0']
res = {}
# ---- (A) state heads
def fac(a, T, r):
    s2 = (1 - a ** (2 * T)) / (1 - a ** 2); m2 = ((1 - a ** T) / (1 - a)) ** 2; return s2 + r * m2
grp_ab = [[ab[j, rank[j, g * 8:(g + 1) * 8]] for g in range(4)] for j in range(24)]
lay = np.repeat(np.arange(24), 4); gi = np.tile(np.arange(4), 24); rows = []
for T in (512, 16384):
    for r in (0, 0.01, 0.1, 1, 10, 100):
        pred = np.array([fac(grp_ab[j][g], T, r).sum() for j in range(24) for g in range(4)]); row = dict(T=T, mu2_over_s2=r)
        for i, w in enumerate((32, 16, 8, 6, 4, 2)):
            if i == 0: continue
            row[f'rho_w{w}'] = float(spearmanr(pred, st[:, i])[0])
        rows.append(row)
res['A_abar_only_spearman'] = rows
res['A_baselines'] = {f'w{w}': dict(vs_group_rank=float(spearmanr(gi, st[:, i])[0]), vs_layer=float(spearmanr(lay, st[:, i])[0])) for i, w in enumerate((32, 16, 8, 6, 4, 2)) if i}
# width law: per-group cost ratio between widths (D(c) from the formula is the same for all heads -> sigma^2 ratio must be group independent)
res['A_width_ratio'] = {f'{a}->{b}': dict(median=float(np.median(st[:, j] / np.maximum(st[:, i], 1e-12))), q10=float(np.quantile(st[:, j] / np.maximum(st[:, i], 1e-12), .1)), q90=float(np.quantile(st[:, j] / np.maximum(st[:, i], 1e-12), .9))) for (a, i), (b, j) in [((8, 2), (4, 4)), ((6, 3), (4, 4)), ((4, 4), (2, 5))]}
# (A3) group-level fit with one free F per layer-independent scale: log cost = log F_group + log factor -> how much of log-variance does the T/mu part (ā) carry beyond group rank + layer?
def r2(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; return 1 - e.var() / y.var()
lc = {}
for i, w in ((3, 6), (4, 4), (5, 2)):
    y = np.log(np.maximum(st[:, i], 1e-9)); ok = st[:, i] > 1e-7
    X0 = np.c_[np.ones(96), np.eye(24)[lay], np.eye(4)[gi][:, 1:]]
    xs = np.log(np.array([fac(grp_ab[j][g], 16384, 0).sum() for j in range(24) for g in range(4)]))
    lc[f'w{w}'] = dict(n=int(ok.sum()), r2_layer_rank=float(r2(X0[ok], y[ok])), r2_plus_abar16K=float(r2(np.c_[X0, xs][ok], y[ok])), r2_abar_only=float(r2(np.c_[np.ones(96), xs][ok], y[ok])))
res['A_logvar'] = lc
# ---- (B) additive vs banded on 63 measured plans
lg = P.layer_of_group(); base = float(z['base']); X, Y, ids = [], [], []
for f in sorted(glob.glob(R + '/dp/v1/plans/fp*.json')) + sorted(glob.glob(R + '/p3b/dm_inbox/*.json')):
    p = json.load(open(f)); c = (R + '/p3b/cells_v1/' + ('fp%06d' % p['idx'] if '/fp' in f else os.path.basename(f)[:-5]) + '.json')
    if not os.path.exists(c): continue
    if '/fp' in f and not os.path.exists(c): continue
    X.append(p['x']); Y.append(json.load(open(c))['last512']); ids.append(os.path.basename(f))
X = np.array(X); Y = np.array(Y)
def unit(x): return np.array([kv[u, x[u]] for u in range(16)] + [st[u - 16, x[u]] for u in range(16, 112)])
U = np.array([unit(x) for x in X]); J = Y - float(z['base']) if False else Y
nb = 4; band = np.minimum(lg * nb // 32, nb - 1)
def feats(U, mode):
    if mode == 'add': return U.sum(1, keepdims=True)
    if mode == 'band': return np.stack([U[:, band[:112] == b].sum(1) for b in range(nb)], 1)
    if mode == 'kvst': return np.stack([U[:, :16].sum(1), U[:, 16:].sum(1)], 1)
from scipy.optimize import nnls
B0 = float(z['base'])
def fit(F, y): b, _ = nnls(F, y - B0); return b           # intercept fixed = measured A0 base (8.1e-5); weights >= 0
def pred(F, b): return B0 + F @ b
rep = {}
for mode in ('add', 'kvst', 'band'):
    F = feats(U, mode); pr = np.zeros(len(Y)); 
    for i in range(len(Y)):
        m = np.arange(len(Y)) != i; pr[i] = pred(F[i:i + 1], fit(F[m], Y[m]))[0]
    lr = np.abs(np.log(np.maximum(pr, 1e-9) / Y)); rep[mode] = dict(loo_spearman=float(spearmanr(pr, Y)[0]), loo_mean_abs_log_ratio=float(lr.mean()), loo_max_ratio=float(np.exp(lr.max())), coef=[float(v) for v in fit(F, Y)])
# power law: Y = a * (sum U)^p + c0, grid p
best = None
for p in np.linspace(.6, 1.2, 25):
    F = feats(U, 'add') ** p; pr = np.zeros(len(Y))
    for i in range(len(Y)):
        m = np.arange(len(Y)) != i; pr[i] = pred(F[i:i + 1], fit(F[m], Y[m]))[0]
    e = np.abs(np.log(np.maximum(pr, 1e-9) / Y)).mean()
    if best is None or e < best[0]: best = (e, p, spearmanr(pr, Y)[0])
rep['power'] = dict(loo_mean_abs_log_ratio=float(best[0]), p=float(best[1]), loo_spearman=float(best[2]))
res['B_models'] = rep; res['B_n'] = len(Y); res['B_band_layers'] = [int(np.floor(b * 32 / nb)) for b in range(nb)]
# top-line: sum of unit costs vs measured per plan (for the report)
add = U.sum(1); res['B_ratio_meas_over_add'] = dict(median=float(np.median(Y / np.maximum(add + float(z['base']), 1e-9))), by_decile=[float(np.median((Y / np.maximum(add + float(z['base']), 1e-9))[np.argsort(add)][k::10])) for k in range(10)])
json.dump(res, open(out + '/p3f_cpu.json', 'w'), indent=1); print(json.dumps(res, indent=1)[:6000])
# ---- (B2) power + depth bands: (Y - B0)^(1/p) = sum_b w_b S_b   (monotone transform of an additive sum leaves the DP argmin unchanged; only w_b != const can change picks)
def loo(nbands, p, lam=0.0):
    bd = np.minimum(lg * nbands // 32, nbands - 1); F = np.stack([U[:, bd == b].sum(1) for b in range(nbands)], 1); t = np.maximum(Y - B0, 1e-9) ** (1 / p); pr = np.zeros(len(Y))
    Fs = F ** 1.0
    for i in range(len(Y)):
        m = np.arange(len(Y)) != i; A = np.r_[Fs[m], lam * np.eye(nbands)]; b, _ = nnls(A, np.r_[t[m], lam * np.ones(nbands) * t[m].mean() / max(Fs[m].sum(1).mean(), 1e-12)]); pr[i] = B0 + (Fs[i] @ b) ** p
    return float(np.abs(np.log(pr / Y)).mean()), float(spearmanr(pr, Y)[0]), pr
tab = []
for nb_ in (1, 2, 4):
    for p in (1.0, 1.15, 1.3, 1.5):
        e, s_, _ = loo(nb_, p); tab.append(dict(bands=nb_, p=p, loo_log_err=e, loo_spearman=s_))
res['B2'] = tab
json.dump(res, open(out + '/p3f_cpu.json', 'w'), indent=1)
for r in tab: print(r)
