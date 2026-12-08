# 11-24 (user: "splitting 3 depth is quite heuristic"): let the DATA choose the depth resolution of the prior's exchange rates.
# Model (Gaussian, empirical Bayes): RULER macro (4 non-verdict families) of config x
#     y(x) = a_pool - c * s(x) - sum_{g,l} delta_{g,l} X_{g,l}(x) + eps,     s = sum_{g,l} X_{g,l} + KV remainder  (= additive J)
# X_{g,l} = the per-module JSD marginal of group g (qk2, vo2, mlp2, kc2, vc2, kp64, vp64 - utils/price_adj.py decomposition) at layer l;
# rate r_{g,l} = 1 + delta_{g,l} / c. Priors on delta_g (one per group, scale sigma_g):
#   none   : delta = 0                          (J alone, r = 1)
#   thirds : delta constant within each depth third, independent thirds  (the current jr_rates_nv design)
#   gp     : delta_g(l) ~ GP over layer index, squared-exponential, length scale ell fitted (ell -> 0 = per-layer, large = constant)
#   layer  : independent per layer
# Hyperparameters (sigma_g, ell, noise) by type-II maximum likelihood; models compared by log marginal likelihood and 10-fold CV
# predictive log density / RMSE. Data: the configs with non-verdict RULER at 16K on the current quantizer (AWQ + KIVI + ThinK,
# sink 8, KV rotation): Llama rotpool (94 mixed configs, m_rot_s1) + the axis-alone map (FP16 + 21 cells); each pool its own
# intercept (different RULER prompt sets). No verdict data. Usage: M=Llama-3.1-8B-Instruct python3 tests/analysis/depth_rates.py
import os, sys, json, csv, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, '.')
from utils.price_adj import PriceAdj, GRP
m = os.environ.get('M', 'Llama-3.1-8B-Instruct'); T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
P = PriceAdj(f'tests/analysis/jr_rates_nv_{m}.json'); L = P.L
FAM = {'retrieval': [f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')],
       'tracing': ['ruler_vt'], 'aggregation': ['ruler_cwe', 'ruler_fwe'], 'qa': ['ruler_qa_squad', 'ruler_qa_hotpot']}
G = ['qk2', 'vo2', 'mlp2', 'kc2', 'vc2', 'kp64', 'vp64']
def feats(a):
    X = np.zeros((len(G), L)); rem = 0.0
    for mod, g in GRP.items():
        for l in range(L): X[G.index(g), l] += P.dw(mod, l, a['q']['w'][mod][l])
    for kind, kk, c1, c2 in (('ke', 'k', 'kc2', 'kp64'), ('ve', 'v', 'vc2', 'vp64')):
        for l in range(L):
            bg, p = a['q'][kk][l], a['p'][kk][l]
            tot = P.dkv(kind, l, bg, p); db = P.dkv(kind, l, bg, 0) if p else tot; dp = P.dkv(kind, l, [4, 128], p) if p else 0.0
            X[G.index(c1), l] += db; X[G.index(c2), l] += dp; rem += tot - db - dp
    return X, rem
def macro(t2s): return np.mean([np.mean([t2s[t] for t in ts]) for ts in FAM.values()])
rows = []                                                    # (pool, arch, y)
RP = f'save/awq_table/2609281800_{m}_{T}_rotpool'
if os.path.exists(RP):
    A = {int(r['idx']): json.loads(r['arch_json']) for r in csv.DictReader(open(RP + '/archs.csv'))}
    for i, a in A.items():
        f = f'{RP}/m_rot_s1/result_{i}.json'
        if not os.path.exists(f): continue
        R = json.load(open(f)).get('ruler', {})
        if all(t in R for ts in FAM.values() for t in ts): rows.append((0, a, 100 * macro({t: float(R[t]) for ts in FAM.values() for t in ts})))
AD = f'save/awq_table/2611210130_{m}_{T}_axisalone'; tag = 'h200' if m.startswith('Qwen') else 'pro'
for r in csv.DictReader(open(AD + '/archs.csv')):
    f = f'{AD}/m_ruler16k_{tag}/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'
    if not os.path.exists(f): continue
    S = {}
    for x in map(json.loads, open(f)): S.setdefault(x['task'], []).append(100 * float(x['score']))
    if all(t in S for ts in FAM.values() for t in ts): rows.append((1, json.loads(r['arch_json']), macro({t: np.mean(v) for t, v in S.items()})))
npool = 1 + max(p for p, _, _ in rows); n = len(rows)
FX = [feats(a) for _, a, _ in rows]; X = np.stack([f[0] for f in FX]); s = X.sum((1, 2)) + np.array([f[1] for f in FX])
y = np.array([v for _, _, v in rows])
print(f'== {m}: {n} configs ({sum(p == 0 for p, _, _ in rows)} rotpool, {sum(p == 1 for p, _, _ in rows)} axis-alone); y = RULER 16K macro, 4 families')
xs = 1.0 / np.abs(X).max(); X_ = X * xs                       # feature scale (JSD units are ~1e-3); s on the same scale
Fm = np.column_stack([np.array([p == k for p, _, _ in rows], float) for k in range(npool)] + [-s * xs])
lidx = np.arange(L); thirds = np.array([0 if l < L // 3 else 1 if l < 2 * L // 3 else 2 for l in range(L)])
def Kdepth(kind, ell):
    if kind == 'thirds': return (thirds[:, None] == thirds[None, :]).astype(float)
    if kind == 'layer': return np.eye(L)
    return np.exp(-0.5 * (lidx[:, None] - lidx[None, :]) ** 2 / ell ** 2) + 1e-8 * np.eye(L)
def cov(th, kind, Xa):
    nz = len(Xa); C = np.exp(2 * th[0]) * np.eye(nz)
    if kind == 'none': return C
    ell = np.exp(th[1 + len(G)]) if kind == 'gp' else None; Kd = Kdepth(kind, ell)
    for gi in range(len(G)): Xg = Xa[:, gi, :]; C = C + np.exp(2 * th[1 + gi]) * Xg @ Kd @ Xg.T
    return C
def nlml(th, kind, Xa, ya, Fa):
    C = cov(th, kind, Xa) + Fa @ (1e4 * np.eye(Fa.shape[1])) @ Fa.T * 1.0  # broad Gaussian prior on intercepts and slope c
    try: Lc = np.linalg.cholesky(C)
    except np.linalg.LinAlgError: return 1e10
    al = np.linalg.solve(Lc, ya); return 0.5 * al @ al + np.log(np.diag(Lc)).sum() + 0.5 * len(ya) * np.log(2 * np.pi)
def fit(kind, Xa, ya, Fa):
    k = 1 + (len(G) if kind != 'none' else 0) + (1 if kind == 'gp' else 0); best = None
    for st in ([0.0] + [1.0] * (k - 1), [0.5] + [2.0] * (k - 1), [0.0] + [0.0] * (k - 1)):
        x0 = np.array(st, float)
        if kind == 'gp': x0[-1] = np.log(4.0)
        r = minimize(nlml, x0, args=(kind, Xa, ya, Fa), method='L-BFGS-B', bounds=[(-5, 6)] * (k - (kind == 'gp')) + ([(np.log(0.5), np.log(4 * L))] if kind == 'gp' else []))
        if best is None or r.fun < best.fun: best = r
    return best
def predict(th, kind, Xa, ya, Fa, Xb, Fb):
    Bp = 1e4 * np.eye(Fa.shape[1]); C = cov(th, kind, Xa) + Fa @ Bp @ Fa.T
    if kind == 'none': Kab = Fb @ Bp @ Fa.T; Kbb = Fb @ Bp @ Fb.T
    else:
        ell = np.exp(th[1 + len(G)]) if kind == 'gp' else None; Kd = Kdepth(kind, ell)
        Kab = Fb @ Bp @ Fa.T + sum(np.exp(2 * th[1 + gi]) * Xb[:, gi, :] @ Kd @ Xa[:, gi, :].T for gi in range(len(G)))
        Kbb = Fb @ Bp @ Fb.T + sum(np.exp(2 * th[1 + gi]) * Xb[:, gi, :] @ Kd @ Xb[:, gi, :].T for gi in range(len(G)))
    mu = Kab @ np.linalg.solve(C, ya); V = np.diag(Kbb - Kab @ np.linalg.solve(C, Kab.T)) + np.exp(2 * th[0])
    return mu, V
rg = np.random.default_rng(0); folds = rg.permutation(n) % 10
for kind in ('none', 'thirds', 'gp', 'layer'):
    r = fit(kind, X_, y, Fm); lp, se = [], []
    for k in range(10):
        tr, te = folds != k, folds == k; rr = fit(kind, X_[tr], y[tr], Fm[tr])
        mu, V = predict(rr.x, kind, X_[tr], y[tr], Fm[tr], X_[te], Fm[te])
        lp += list(-0.5 * np.log(2 * np.pi * V) - 0.5 * (y[te] - mu) ** 2 / V); se += list((y[te] - mu) ** 2)
    extra = f', length scale {np.exp(r.x[-1]):.1f} layers' if kind == 'gp' else ''
    print(f'  {kind:7s}: log marginal likelihood {-r.fun:8.2f} | 10-fold CV log density {np.mean(lp):7.3f} / config, RMSE {np.sqrt(np.mean(se)):.2f} points{extra}')
