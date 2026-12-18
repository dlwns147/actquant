"""E-0151 p1 step 3-4: scores of frozen forecasts vs measured JSD on tokens 2,049-16,384 (indices 2048..16383)."""
import json, sys, numpy as np
from scipy.stats import spearmanr, beta
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0151'
M = sys.argv[1]  # dir with S_<plan>.npz for the 15 X plans
fc = json.load(open(f'{E}/results/forecasts.json'))
plans = list(fc['plans'])
xs = [n for n in plans if n.startswith('X')]
def load(n):
    if n == 'K3V3': p = '/SSD/actquant_rloop/work/rloop/experiments/E-0149/results/pilot/S_K3V3.npz'
    elif n == 'MIX_oddK4V2': p = '/SSD/actquant_rloop/work/rloop/experiments/E-0149/results/pilot/S_MIX.npz'
    else: p = f'{M}/S_{n}.npz'
    return np.load(p)['jsd'][2048:16384].astype(np.float64)
J = {n: load(n) for n in plans}
B = J['K3V3'].reshape(14, 1024).mean(1)
blk = {n: J[n].reshape(14, 1024).mean(1) for n in plans}
meas = {n: float(J[n].mean()) for n in plans}
models = ['C_joint', 'C_diag', 'G', 'e_o', 'defect_key', 'extra_shadow_jsd_full_eps']
sixteen = ['K3V3'] + xs
rng = np.random.default_rng(151)
def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)
res = {'measured_mean_jsd_2049_16384': meas, 'n_blocks': 14, 'models': {}}
res['pair'] = dict(K3V3=meas['K3V3'], MIX=meas['MIX_oddK4V2'], diff=meas['MIX_oddK4V2'] - meas['K3V3'])
d = blk['MIX_oddK4V2'] - blk['K3V3']; bs = [rng.choice(d, 14).mean() for _ in range(4000)]
res['pair']['diff_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
for m in models:
    f = fc[m]
    sg = [np.sign(f[n] - f['K3V3']) for n in xs]; ms = [np.sign(meas[n] - meas['K3V3']) for n in xs]
    hit = sum(1 for a, b in zip(sg, ms) if a == b); tie = sum(1 for a in sg if a == 0)
    lo, hi = cp(hit, len(xs))
    rho = spearmanr([f[n] for n in sixteen], [meas[n] for n in sixteen]).statistic
    bsr = []
    for _ in range(2000):
        ix = rng.integers(0, 14, 14); mm = [blk[n][ix].mean() for n in sixteen]
        r = spearmanr([f[n] for n in sixteen], mm).statistic
        if not np.isnan(r): bsr.append(r)
    ci = [float(np.percentile(bsr, 2.5)), float(np.percentile(bsr, 97.5))]
    pair = dict(f_K3V3=f['K3V3'], f_MIX=f['MIX_oddK4V2'], f_diff=f['MIX_oddK4V2'] - f['K3V3'],
                ratio_K3V3=f['K3V3'] / meas['K3V3'], ratio_MIX=f['MIX_oddK4V2'] / meas['MIX_oddK4V2'], ratio_diff=(f['MIX_oddK4V2'] - f['K3V3']) / res['pair']['diff'])
    res['models'][m] = dict(sign_hits=hit, n=len(xs), ties=tie, sign_acc=hit / len(xs), sign_ci=[lo, hi], spearman=float(rho), spearman_ci=ci,
                            predicts=bool(lo > 0.5 and ci[0] > 0), pair=pair)
json.dump(res, open(f'{E}/results/scores.json', 'w'), indent=1)
print('measured', {n: round(v * 1e3, 3) for n, v in meas.items()})
print('pair', res['pair'])
for m, r in res['models'].items(): print(m.ljust(28), f"sign {r['sign_hits']}/{r['n']} ties {r['ties']} CI {r['sign_ci'][0]:.2f}-{r['sign_ci'][1]:.2f}  rho {r['spearman']:.2f} [{r['spearman_ci'][0]:.2f},{r['spearman_ci'][1]:.2f}] predicts={r['predicts']}  ratio K3V3 {r['pair']['ratio_K3V3']:.2f} MIX {r['pair']['ratio_MIX']:.2f} diff {r['pair']['ratio_diff']:.2f}")
