"""Fisher-oracle noise ceiling from the existing sens files (CPU, no model). The Exp 0 Fisher target is sum over the 64 reads after a write of
mean_s (G_s . c)^2 with S = 2 VJP samples. Per-sample terms are not stored, so the split-half reliability is measured on the sampled factor
alone: per head, windowed Fisher energy F_s = sum_{reads} ||G_s||^2 (norm proxy) and sum_{reads} (G_s . u)^2 for a fixed random unit u per head
(single-direction proxy, closer to the target's projection). Spearman over heads within width per (history, slot) [mode A] and over slots
per head [mode B], s=1 vs s=2; Spearman-Brown to the 2-sample mean r2 = 2r/(1+r); ceiling on any predictor's rho = sqrt(r2).
usage: fceil185.py PLAN.pt OUT.json SENS.npz..."""
import sys, json, numpy as np, torch
from scipy.stats import spearmanr, rankdata
plan = torch.load(sys.argv[1], weights_only=False)['plan']; out = sys.argv[2]; files = sys.argv[3:]
SW, HOR = 16, 64; rng = np.random.default_rng(0)
bits = np.array([[int(plan[j][0][h]) for h in range(32)] for j in range(24)])
U = rng.standard_normal((24, 32, 128)); U /= np.linalg.norm(U, axis=-1, keepdims=True)
def rho_rows(X, Y):        # Spearman per row
    rx = np.apply_along_axis(rankdata, -1, X); ry = np.apply_along_axis(rankdata, -1, Y)
    rx -= rx.mean(-1, keepdims=True); ry -= ry.mean(-1, keepdims=True)
    return (rx * ry).sum(-1) / np.sqrt((rx * rx).sum(-1) * (ry * ry).sum(-1) + 1e-30)
res = {'norm': {'A': [], 'B': []}, 'dir': {'A': [], 'B': []}}
for f in files:
    z = np.load(f); G = z['G16']; sc = z['sc'].astype(np.float64)               # [S, T, 24, 32, 128]
    S, T = G.shape[:2]
    Fn = np.zeros((S, 0, 24, 32)); Fd = np.zeros((S, 0, 24, 32)); wn, wd = [], []
    for t0 in range(0, T - HOR, SW):
        g = G[:, t0 + 1:t0 + 1 + HOR].astype(np.float64) * sc[None, None, :, None, None]
        wn.append((g * g).sum((1, 4))); wd.append((np.einsum('stjhv,jhv->stjh', g, U) ** 2).sum(1))
    for nm, W in (('norm', np.stack(wn, 1)), ('dir', np.stack(wd, 1))):    # [S, slots, 24, 32]
        A = []
        for b in np.unique(bits):
            m = bits == b
            if m.sum() < 5: continue
            X = W[0][:, m]; Y = W[1][:, m]; A.append(np.nanmean(rho_rows(X, Y)))
        res[nm]['A'].append(float(np.mean(A)))
        X = W[0].reshape(W.shape[1], -1).T; Y = W[1].reshape(W.shape[1], -1).T
        res[nm]['B'].append(float(np.nanmean(rho_rows(X, Y))))
    print(f, {k: (v['A'][-1], v['B'][-1]) for k, v in res.items()}, flush=True)
def boot(v):
    v = np.array(v); b = v[rng.integers(0, len(v), (2000, len(v)))].mean(1); return dict(m=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(v))
o = {}
for nm in res:
    for md in ('A', 'B'):
        r = boot(res[nm][md]); r2 = 2 * r['m'] / (1 + r['m']); o[f'{nm}_{md}'] = dict(split_half=r, sb2=r2, ceiling=float(np.sqrt(max(r2, 0))))
json.dump(o, open(out, 'w'), indent=1); print(json.dumps(o, indent=1))
