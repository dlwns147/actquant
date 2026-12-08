# 12-01 RDG PRECONDITION (registered PROJECT.md 12-01): rate-distortion model of J on part totals, its optimum per budget vs s0le / knapsack, and archive coverage there.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.optimize import least_squares, minimize
from utils.func import get_net_info
m = 'Qwen3-8B'; cfg = json.load(open('config/qwen3.json'))[m]; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
src = open('tests/analysis/xmodel_metric.py').read(); i0 = src.index('def comp'); exec(src[i0:src.index('_f = feats')])
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
AR = json.load(open('save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats'))['archive']
F = np.array([comp(e[0], cfg)[:6] for e in AR]); J = np.array([float(e[1]) for e in AR]); MEM = np.array([mem(e[0]) for e in AR])
print(f'{len(AR)} archive configs; J range {J.min():.4f}-{J.max():.4f}; memory {MEM.min():.3f}-{MEM.max():.3f} GiB')
X1 = np.c_[np.ones(len(F)), F]; mc, *_ = np.linalg.lstsq(X1, MEM, rcond=None); r = MEM - X1 @ mc; print(f'memory affine in totals: R^2 {1 - r.var() / MEM.var():.5f}, max |res| {np.abs(r).max():.4f} GiB; coef ' + ' '.join(f'{x:+.4f}' for x in mc))
def model(p, f):
    e = np.exp(p); A, M, K, V, kk, vk = f.T
    return np.log(e[0] * np.exp(-e[1] * A) + e[2] * np.exp(-e[3] * M) + kk * e[4] * np.exp(-e[5] * K) + (1 - kk) * e[6] + vk * e[7] * np.exp(-e[8] * V) + (1 - vk) * e[9] + e[10])
fit = lambda f, y: least_squares(lambda p: model(p, f) - np.log(y), np.log(np.r_[[1, 1.4] * 4 + [0.01] * 3][:11] if False else np.array([1, 1.4, 1, 1.4, 1, 1.4, 0.05, 1, 1.4, 0.05, 1e-4])), max_nfev=4000).x
rng = np.random.default_rng(0); idx = rng.permutation(len(J)); folds = np.array_split(idx, 5); pr = np.zeros(len(J))
for f_ in folds:
    tr = np.setdiff1d(idx, f_); pr[f_] = model(fit(F[tr], J[tr]), F[f_])
y = np.log(J); print(f'5-fold R^2 on ln J: {1 - ((pr - y) ** 2).sum() / ((y - y.mean()) ** 2).sum():.4f}')
P = fit(F, J); e = np.exp(P); print('per-bit distortion ratio beta = exp(g): attW %.2f mlpW %.2f K %.2f V %.2f' % tuple(np.exp(e[[1, 3, 5, 8]])))
S = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))); KN = list(csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T}_finals/archs.csv')))
lo = F.min(0); hi = F.max(0); print('feature support (archive min / max): ' + ' '.join(f'{a_:.2f}/{b_:.2f}' for a_, b_ in zip(lo, hi)))   # 12-01 fix: optimise inside the archive's support (first run extrapolated to Kkeep 0)
NM = ['attW', 'mlpW', 'K', 'V', 'Kkeep', 'Vkeep']; NM = ['attW', 'mlpW', 'K', 'V', 'Kkeep', 'Vkeep']
for b, r_ in enumerate(S):
    B = float(r_['budget']); fs = np.array(comp(json.loads(r_['arch_json']), cfg)[:6]); fk = np.array(comp(json.loads(KN[2 * b + 1]['arch_json']), cfg)[:6])
    best = None
    for s0 in [fs, fk] + [lo + (hi - lo) * rng.random(6) for _ in range(20)]:
        o = minimize(lambda f: model(P, f[None])[0], np.clip(s0, lo, hi), bounds=list(zip(lo, hi)), constraints=[{'type': 'ineq', 'fun': lambda f: B - (mc[0] + mc[1:] @ f)}], method='SLSQP')
        if o.success and (best is None or o.fun < best.fun): best = o
    fo = best.x; band = (MEM <= B) & (MEM >= B - 0.1); near = band & (np.abs(F[:, :4] - fo[:4]) <= 0.15).all(1)
    dd = fo - fs; kd = fk - fs
    flag = any(abs(dd[j]) >= 0.15 and np.sign(dd[j]) == np.sign(kd[j]) and kd[j] != 0 for j in (0, 2, 3))
    print(f'  {B:.3f}: RD-opt ' + ' '.join(f'{n} {x:.2f}' for n, x in zip(NM, fo)) + f' (model lnJ {best.fun:+.3f})')
    print(f'         s0le   ' + ' '.join(f'{n} {x:.2f}' for n, x in zip(NM, fs)) + f' (model {model(P, fs[None])[0]:+.3f}, measured {np.log(float(r_["j"])):+.3f})')
    print(f'         knap   ' + ' '.join(f'{n} {x:.2f}' for n, x in zip(NM, fk)) + f' (model {model(P, fk[None])[0]:+.3f})')
    print(f'         RD - s0le: ' + ' '.join(f'{n} {x:+.2f}' for n, x in zip(NM, dd)) + f' | knapsack-way & >= 0.15: {flag} | archive in band {band.sum()}, near RD-opt {near.sum()} ({100 * near.sum() / max(band.sum(), 1):.1f} %)')
# 12-01 addendum: measured J of archive configs near the RD optimum (is the optimum real or an additivity artifact?)
for b, r_ in enumerate(S):
    B = float(r_['budget']); fs = np.array(comp(json.loads(r_['arch_json']), cfg)[:6]); best = None
    for s0 in [fs] + [lo + (hi - lo) * rng.random(6) for _ in range(20)]:
        o = minimize(lambda f: model(P, f[None])[0], np.clip(s0, lo, hi), bounds=list(zip(lo, hi)), constraints=[{'type': 'ineq', 'fun': lambda f: B - (mc[0] + mc[1:] @ f)}], method='SLSQP')
        if o.success and (best is None or o.fun < best.fun): best = o
    band = (MEM <= B) & (MEM >= B - 0.1); near = band & (np.abs(F[:, :4] - best.x[:4]) <= 0.15).all(1)
    if near.any(): print(f'  {B:.3f}: near RD-opt n {near.sum()}: measured lnJ best {np.log(J[near].min()):+.3f} median {np.log(np.median(J[near])):+.3f} (RD model at opt {best.fun:+.3f}; s0le measured {np.log(float(r_["j"])):+.3f}; in-band best {np.log(J[band].min()):+.3f})')
