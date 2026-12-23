"""coef191.py: step 4a scorer (plan.md, amended). out/rep/g_PLAN.loc.jsonl.gain.npz -> per layer and head: gamma, beta (e ~ gamma U + beta (O - U)_perp, pooled sums), shares of |e|^2 explained: fit on half of the texts, scored on the other half (both ways); mean error matrix share = <mean of half A, mean of half B> x n / |e|^2. Writes results/step4a.json and out/coef/PLAN.npz (gamma, beta, mean from ALL texts) for step 4b"""
import json, os, sys, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/'; os.makedirs(D + 'coef', exist_ok=True); P = sys.argv[1:] or ['HX1017', 'HG7', 'DB7', 'W5S', 'W5E']; o = {}; C = {}
def fit(s):      # s [.., 8] pooled: eU UU ee eO OO UO eD DD ; D = O - U ; Dp = D - (UD / UU) U
    UD = s[..., 5] - s[..., 1]; t = UD / s[..., 1]; g = s[..., 0] / s[..., 1]; DpDp = np.maximum(s[..., 7] - t * UD, 1e-30); b = (s[..., 6] - t * s[..., 0]) / DpDp; return g, b
def gain(s, g, b):   # energy removed from |e|^2 on sums s by gamma U, by beta Dp (coefficients from elsewhere; Dp formed with the t of s)
    UD = s[..., 5] - s[..., 1]; t = UD / s[..., 1]; DpDp = np.maximum(s[..., 7] - t * UD, 1e-30); eDp = s[..., 6] - t * s[..., 0]
    return 2 * g * s[..., 0] - g * g * s[..., 1], 2 * b * eDp - b * b * DpDp
for p in P:
    z = np.load(D + f'rep/g_{p}.loc.jsonl.gain.npz'); a = z['acc'].sum(3); n = int(z['n']); H = [a[i::2].sum(0) for i in (0, 1)]; al = a.sum(0); g, b = fit(al); f = [fit(h) for h in H]; ee = al[..., 2]
    dg = sum(gain(H[1 - i], *f[i])[0] for i in (0, 1)); db = sum(gain(H[1 - i], *f[i])[1] for i in (0, 1)); mm = (z['meanh'][0].astype(np.float64) * z['meanh'][1]).sum((-1, -2)) * n * len(a)
    L = lambda x: x.sum(1); tot = lambda x: round(float(100 * x.sum() / ee.sum()), 3); act = ee > 1e-9 * al[..., 1]
    q = o[p] = dict(n=n, texts=len(a), err_over_state=[round(float(v), 5) for v in L(ee) / L(al[..., 1])], gain_share=[round(float(100 * v), 3) for v in L(dg) / L(ee)], stay_share=[round(float(100 * v), 3) for v in L(db) / L(ee)], mean_share=[round(float(100 * v), 3) for v in L(mm) / L(ee)], total_share_gain_stay_mean=[tot(dg), tot(db), tot(mm)],
        gamma_layer=[round(float(v), 6) for v in L(al[..., 0]) / L(al[..., 1])], beta_layer_median=[round(float(np.median(v)), 5) for v in b], same_sign_halves=dict(gamma=round(float((np.sign(f[0][0]) == np.sign(f[1][0]))[act].mean()), 3), beta=round(float((np.sign(f[0][1]) == np.sign(f[1][1]))[act].mean()), 3)), gamma_neg=round(float((g < 0)[act].mean()), 3), beta_pos=round(float((b > 0)[act].mean()), 3),
        corr_halves=dict(gamma=round(float(np.corrcoef(f[0][0][act], f[1][0][act])[0, 1]), 3), beta=round(float(np.corrcoef(f[0][1][act], f[1][1][act])[0, 1]), 3)))
    C[p] = (g, b); np.savez_compressed(D + f'coef/{p}.npz', gamma=g.astype(np.float32), beta=b.astype(np.float32), mean=z['mean'], n=n, texts=z['text']); print('##', p); [print('  ', k, v) for k, v in q.items()]
for x in range(len(P)): print(P[x], 'corr of gamma over heads with', {P[y]: round(float(np.corrcoef(C[P[x]][0].ravel(), C[P[y]][0].ravel())[0, 1]), 2) for y in range(len(P)) if y != x})
json.dump(o, open('experiments/E-0191/results/step4a.json', 'w'), indent=1)
