"""E-0128 p66 analysis (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128; numpy only). usage: python3 code/ana_p66.py [NP_max=52] [out.json]
Cells p66/cells/PLAN_R<w>_<i>_m1000_s128.json (per_item_whole, 128 windows); base = p64/cells128/PLAN_B2. y_c = mean_win(JSD(B2) - JSD(cell)); design X[c,h]=1 if head h raised. Model y = X b (no intercept; empty set = 0), ridge, lambda by 5-fold CV over cells (folds = whole permutations, i.e. blocks of 12 cells,
so a held-out cell's heads are not all seen in the same permutation), bootstrap over cells (200x) for per-head SE. Writes p66/gains66.npz (gain[768,4] for widths 3,4,6,8; col 6 = midpoint of 4 and 8, interpolated) and the stats json."""
import json, os, sys
import numpy as np
NPM = int(sys.argv[1]) if len(sys.argv) > 1 else 52; OUT = sys.argv[2] if len(sys.argv) > 2 else 'p66/ana66.json'
ld = lambda f: np.array(json.load(open(f))['per_item_whole'], float)
base = ld('p64/cells128/PLAN_B2_m1000_s128.json'); n = 768
def _rk(x):
    x = np.asarray(x, float); o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x): m = x == v; r[m] = r[m].mean()
    return r
sp = lambda a, b: float(np.corrcoef(_rk(a), _rk(b))[0, 1])
def ridge(X, y, lam): return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
R = {}; B = {}
LAMS = [1e-1, 1, 3, 10, 30, 100, 300]
for w in (3, 4, 8):
    des = np.load(f'p66/design_w{w}.npy'); ys = []; cs = []
    for i in range(min(len(des), 12 * NPM)):
        f = f'p66/cells/PLAN_R{w}_{i}_m1000_s128.json'
        if not os.path.exists(f): break
        ys.append(base - ld(f)); cs.append(i)
    nc = len(cs) // 12 * 12; ys = ys[:nc]; cs = cs[:nc]    # whole permutations only (balanced)
    if nc < 120: print('w', w, 'too few cells', nc); continue
    Y = np.array(ys); y = Y.mean(1); sey = Y.std(1, ddof=1) / np.sqrt(Y.shape[1])
    X = np.zeros((nc, n)); 
    for r, i in enumerate(cs): X[r, des[i]] = 1
    perm = np.arange(nc) // 12; folds = perm % 5; cv = {}
    for lam in LAMS:
        pr = np.zeros(nc)
        for k in range(5):
            tr = folds != k; pr[~tr] = X[~tr] @ ridge(X[tr], y[tr], lam)
        cv[lam] = 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    lam = max(cv, key=cv.get); pr = np.zeros(nc)
    for k in range(5):
        tr = folds != k; pr[~tr] = X[~tr] @ ridge(X[tr], y[tr], lam)
    slope = float(np.polyfit(pr, y, 1)[0]); b = ridge(X, y, lam); rng = np.random.default_rng(1); bs = []
    for _ in range(200):
        ix = rng.integers(0, nc, nc); bs.append(ridge(X[ix], y[ix], lam))
    se = np.std(bs, 0, ddof=1); B[w] = (b, se)
    R[f'w{w}'] = dict(n_cells=nc, lam=lam, cv_r2_by_lam={str(k): float(v) for k, v in cv.items()}, cv_r2=float(cv[lam]), heldout_slope_actual_on_pred=slope, mean_cell_gain_e4=float(y.mean() * 1e4), median_cell_se_e4=float(np.median(sey) * 1e4),
        frac_head_lt_2se=float((np.abs(b) < 2 * se).mean()), frac_neg=float((b < 0).mean()), median_effect_e5=float(np.median(b) * 1e5), median_se_e5=float(np.median(se) * 1e5), sum_effects_e4=float(b.sum() * 1e4))
if not B: print('no data'); sys.exit(1)
G64 = np.load('p64/gains128.npz')['gain']; ci = {3: 0, 4: 1, 6: 2, 8: 3}
Z = np.load('p52/calib152.npz'); W7 = [int(x) for x in Z['widths']]; c = Z['cost'].astype(float)
sys.path.insert(0, 'code'); import enc128 as E
E.set_ring('code/reservation.json'); rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
P65 = np.load('p66/costs_p65.npz')['mean'] if os.path.exists('p66/costs_p65.npz') else None   # [96,5] widths 2,3,4,6,8: JSD increase vs U_base
for w, (b, se) in B.items():
    eq8 = c[:, 0] - c[:, W7.index(w)]; d = dict(spearman_p64_single=sp(b, G64[:, ci[w]]), spearman_eq8=sp(b, eq8))
    if P65 is not None:
        gs = np.zeros(96)
        for h in range(n): gs[gid[h]] += b[h]
        d['spearman_p65_group'] = sp(gs, P65[:, 0] - P65[:, {3: 1, 4: 2, 8: 4}[w]])
    R[f'w{w}'].update(d)
if all(w in B for w in (3, 4, 8)):
    G = np.zeros((n, 4)); G[:, 0] = B[3][0]; G[:, 1] = B[4][0]; G[:, 3] = B[8][0]; G[:, 2] = (G[:, 1] + G[:, 3]) / 2     # width 6 interpolated
    SE = np.zeros((n, 4)); SE[:, 0] = B[3][1]; SE[:, 1] = B[4][1]; SE[:, 3] = B[8][1]; SE[:, 2] = (SE[:, 1] + SE[:, 3]) / 2
    np.savez('p66/gains66.npz', gain=G, se=SE, widths=np.array([3, 4, 6, 8]))
json.dump(R, open(OUT, 'w'), indent=1); print(json.dumps(R, indent=1))
