"""E-0128 p61 analysis (login node, numpy). usage (cwd E-0128): python3 code/ana_p61.py <p61 dir with cells_*/ and calib161.npz> <out.json>
(a) stride-1 window JSD cost = JSD(plan) - JSD(U_base) per window (cells_D<D>_s1_b<h>/PLAN_<tag>_m1000_s1.json, per_item_whole; batch h = windows h, h+4, ...), (d) same at stride D (cells_D<D>_sD),
(b) Eq. 8 reference estimate 0.125 * sum_t sum_{h in group} (G e)^2 / D (JSD ~ KL/4, Eq. 8 = (G e)^2 / 2), (c) the same on the deployed-like trajectory (first nsim windows). Groups = those with cells present."""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, 'code'); import enc128 as E
R = sys.argv[1]; Z = np.load(f'{R}/calib161.npz'); DS = [int(x) for x in Z['Ds']]; WS = [int(x) for x in Z['widths']]; nsim = int(Z['nsim']); names = list(Z['names'])
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(24 * 32, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
rng = np.random.default_rng(0)
rk = lambda x: np.argsort(np.argsort(x)).astype(float)
spear = lambda x, y: float(np.corrcoef(rk(x), rk(y))[0, 1])
def ld(path): return np.array(json.load(open(path))['per_item_whole'], float) if os.path.exists(path) else None
def cell(D, st, tag):
    if st == 1:
        out = np.full(128, np.nan)
        for h in range(4):
            x = ld(f'{R}/cells_D{D}_s1_b{h}/PLAN_{tag}_m1000_s1.json')
            if x is None: return None
            out[h::4] = x
        return out
    return ld(f'{R}/cells_D{D}_s{D}/PLAN_{tag}_m1000_s{D}.json')
def hsum(x):                                   # [win, Dn, 24, 32, nw] -> [win, Dn, 96, nw]
    n = x.shape[0]; y = np.zeros((n, x.shape[1], 96, x.shape[-1])); xx = x.reshape(n, x.shape[1], 24 * 32, -1)
    for h in range(24 * 32): y[:, :, gid[h], :] += xx[:, :, h, :]
    return y
cwr = hsum(Z['cw_ref']); cwd = hsum(Z['cw_dep']); ph_r = np.zeros_like(cwr); ph_d = np.zeros_like(cwr)
for src, dst in ((Z['phi_ref'], ph_r), (Z['phi_dep'], ph_d)): dst[:] = hsum(src) / 8                        # group mean over its 8 heads
out = dict(widths=WS, Ds=DS, nsim=int(nsim)); table = []
for di, D in enumerate(DS):
    base1 = cell(D, 1, 'U_base'); baseD = cell(D, D, 'U_base')
    if base1 is None or baseD is None: continue
    for bi, wd in enumerate(WS):
        gs, A, Dd = [], [], []
        for g in range(96):
            tag = f'U_st_{g // 4}_{g % 4}_{wd}'; c1 = cell(D, 1, tag); cD = cell(D, D, tag)
            if c1 is None or cD is None: continue
            gs.append(g); A.append(c1 - base1); Dd.append(cD - baseD)
        if len(gs) < 8: continue
        A = np.array(A); Dd = np.array(Dd); gs = np.array(gs); n = A.shape[1]
        Bp = 0.125 * cwr[:, di, gs, bi].T / D; Cp = 0.125 * cwd[:nsim, di, gs, bi].T / D            # [g, win]
        def stats(w, ws):
            a = A[:, w].mean(1); d = Dd[:, w].mean(1); b = Bp[:, w].mean(1); c = Cp[:, ws].mean(1); ac = A[:, ws].mean(1)
            return a, d, b, c, ac
        w_all = np.arange(n); w_sim = np.arange(nsim)
        a, d, b, c, ac = stats(w_all, w_sim); ph = lambda w, P: P[:nsim, di, gs, bi].mean(0) if False else None
        bs = []
        for _ in range(200):
            w = rng.integers(0, n, n); ws = rng.integers(0, nsim, nsim); aa, dd, bb, cc, aac = stats(w, ws); bs.append([spear(aa, bb), spear(aa, dd), spear(aac, cc), spear(aa, cc)])
        bs = np.array(bs); se = bs.std(0)
        ratio = a / np.maximum(b, 1e-12); gr = None
        row = dict(D=int(D), width=int(wd), n_groups=len(gs), a_mean=float(a.mean()), a_se_pair_median=float(np.median(A.std(1, ddof=1) / np.sqrt(n))), b_mean=float(b.mean()), c_mean=float(c.mean()), d_mean=float(d.mean()),
                   rho_a_b=spear(a, b), rho_a_b_se=float(se[0]), rho_a_d=spear(a, d), rho_a_d_se=float(se[1]), rho_a_c_simwin=spear(ac, c), rho_a_c_se=float(se[2]), rho_a_c_allwin=spear(a, c),
                   ratio_ab_median=float(np.median(ratio)), ratio_ab_q25=float(np.percentile(ratio, 25)), ratio_ab_q75=float(np.percentile(ratio, 75)),
                   ratio_ac_median=float(np.median(ac / np.maximum(c, 1e-12))), ratio_cb_median=float(np.median(c / np.maximum(Bp[:, w_sim].mean(1), 1e-12))),
                   phi_ref=float(ph_r[:nsim, di, gs, bi].mean()), phi_dep=float(ph_d[:nsim, di, gs, bi].mean()), dphi_median=float(np.median((ph_d[:nsim, di, gs, bi] - ph_r[:nsim, di, gs, bi]).mean(0))),
                   dphi_q25=float(np.percentile((ph_d[:nsim, di, gs, bi] - ph_r[:nsim, di, gs, bi]).mean(0), 25)), dphi_q75=float(np.percentile((ph_d[:nsim, di, gs, bi] - ph_r[:nsim, di, gs, bi]).mean(0), 75)))
        table.append(row)
    # growth D=32 -> 128 per (group, width) is built below
out['rows'] = table
if len(DS) == 2:
    gr = {}
    for b in WS:
        r = []
        for g in range(96):
            tag = f'U_st_{g // 4}_{g % 4}_{b}'; x = []
            for D in DS:
                c1 = cell(D, 1, tag); b1 = cell(D, 1, 'U_base'); x.append(None if c1 is None or b1 is None else float((c1 - b1).mean()))
            if None not in x and x[0] > 0: r.append(x[1] / x[0])
        if r: gr[b] = dict(n=len(r), median=float(np.median(r)), q25=float(np.percentile(r, 25)), q75=float(np.percentile(r, 75)), ideal_linear=DS[1] / DS[0])
    out['growth_a_D32_to_D128'] = gr
ga = Z['gam_all'].mean(0).reshape(-1); out['share_heads_memory_gt_D'] = {int(D): float((1 / np.maximum(1 - ga, 1e-6) > D).mean()) for D in DS}
out['median_memory_window_tokens'] = float(np.median(1 / np.maximum(1 - ga, 1e-6)))
json.dump(out, open(sys.argv[2], 'w'), indent=1)
for r in table: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
print(json.dumps({k: out[k] for k in ('growth_a_D32_to_D128', 'share_heads_memory_gt_D', 'median_memory_window_tokens') if k in out}))
