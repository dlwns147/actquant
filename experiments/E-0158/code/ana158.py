"""E-0158 p1 analysis (container, numpy only). usage: python3 ana158.py <outdir with stat_*.npz> <sw> <result.json>
cells: F32_y0 (no-op), DB7_y2 (own-scale self check, must equal P), DB7_y0 = P, DB7_y1 = Y.
stat val columns: [norm arm, norm F, best scalar c, res/arm norm, res/F norm, step arm, step F]  per (trace i, rel, GDN layer j) x 32 heads."""
import json, sys, numpy as np, glob, os
od, sw, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]; PF = sys.argv[4] if len(sys.argv) > 4 else 'DB7'; PLANF = sys.argv[5] if len(sys.argv) > 5 else '/SSD/actquant_rloop/E-0128/p52/conv/plan_DB7.pt'
BITS = None
d = __import__('torch').load(PLANF, map_location='cpu'); ks = sorted(d['plan'])
W = np.array([d['plan'][k][0].numpy() for k in ks])            # [24, 32] widths
comp = ~np.isin(W, (16, 32))


def load(tag):
    z = np.load(f'{od}/stat_{tag}.npz'); key = z['key']; val = z['val']
    I = key[:, 0].max() + 1; R = sorted(set(key[:, 1].tolist())); J = 24
    A = np.full((I, len(R), J, 32, 7), np.nan); ri = {r: n for n, r in enumerate(R)}
    for (i, r, j), v in zip(key, val): A[i, ri[r], j] = v
    return A, np.array(R), z['lens'], z['clip']


out = dict(sw=sw)
A = {t: load(t) for t in (f'{PF}_y0', f'{PF}_y1') + (('F32_y0', f'{PF}_y2') if PF == 'DB7' else ())}
R = A[f'{PF}_y0'][1]; lens = A[f'{PF}_y0'][2]; nI = len(lens)
# ---- stop checks
P = A[f'{PF}_y0'][0]; Y = A[f'{PF}_y1'][0]
if PF == 'DB7':
    F = A['F32_y0'][0]
    out['noop_F_norm_ratio_maxdev'] = float(np.nanmax(np.abs(F[..., 0] / F[..., 1] - 1)))
    out['noop_F_dir_err_max'] = float(np.nanmax(F[..., 4]))
    Ys = A['DB7_y2'][0]
    out['Ys_vs_P_state_stat_maxdiff'] = float(np.nanmax(np.abs(Ys[..., :5] - P[..., :5])))
out['P_ratio_at_switch_maxdev'] = float(np.nanmax(np.abs(P[:, R == sw][..., 0] / P[:, R == sw][..., 1] - 1))) if (R == sw).any() else None
# ---- per head series
post = R > sw; Rp = R[post]


def lr(a):                         # log ratio arm/F norm
    return np.log(a[..., 0] / a[..., 1])


def sr(a):                         # scale (step) ratio arm / F
    return np.log(a[..., 5] / a[..., 6])


def tci(x):                        # mean and 95 % half width over axis 0 (traces; nan-aware)
    n = np.sum(~np.isnan(x), 0); m = np.nanmean(x, 0); s = np.nanstd(x, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
    return m, 1.96 * s, n


def slope(y, t):                   # OLS slope of y[..., t] over the last axis, nan rows skipped (per trace)
    t = t.astype(float); m = ~np.isnan(y); tt = np.where(m, t, np.nan)
    tm = np.nanmean(tt, -1, keepdims=True); ym = np.nanmean(y, -1, keepdims=True)
    return np.nansum((tt - tm) * (y - ym), -1) / np.maximum(np.nansum((tt - tm) ** 2, -1), 1e-12)


for name, X in (('P', P), ('Y', Y)):
    S = sr(X)[:, post]                          # [I, T, J, 32]
    S = np.moveaxis(S, 1, -1)                   # [I, J, 32, T]
    sl = slope(S, Rp / 1000.0)                  # per trace slope of log scale ratio per 1K tokens  [I, J, 32]
    m, hw, n = tci(sl)
    ok = comp & (n >= 8)
    out[f'a_{name}_slope_scale_per1k_mean_over_heads'] = float(np.nanmean(m[ok]))
    out[f'a_{name}_heads_rising'] = int(np.sum(ok & (m - hw > 0))); out[f'a_{name}_heads_falling'] = int(np.sum(ok & (m + hw < 0))); out[f'a_{name}_heads_total'] = int(ok.sum())
    out[f'a_{name}_L22H16_slope'] = [float(m[22, 16]), float(hw[22, 16])]
    out[f'a_{name}_scale_ratio_L22H16_by_rel'] = {int(r): float(np.exp(np.nanmean(sr(X)[:, n_, 22, 16]))) for n_, r in enumerate(R) if r >= sw}
    # by width
    for w_ in (2, 3, 4, 6, 8):
        mk = ok & (W == w_)
        if mk.any(): out[f'a_{name}_w{w_}'] = dict(n=int(mk.sum()), mean_slope=float(np.nanmean(m[mk])), rising=int(np.sum(mk & (m - hw > 0))), median_scale_ratio_late=float(np.exp(np.nanmedian(np.nanmean(sr(X)[:, post][:, -3:], 1)[:, mk]))))
# ---- (b) norm growth and direction error removed
late = R >= sw + 2048
for name, X in (('P', P), ('Y', Y)):
    g = np.nanmean(lr(X)[:, late], 1)           # [I, J, 32] mean log norm ratio over the late window (traces with data)
    e = np.nanmean(X[:, late][..., 4], 1)
    out[f'b_{name}_logratio_late_L22H16'] = [float(np.nanmean(g[:, 22, 16])), float(tci(g[:, 22, 16][:, None])[1][0])]
    out[f'b_{name}_dir_err_late_L22H16'] = [float(np.nanmean(e[:, 22, 16])), float(tci(e[:, 22, 16][:, None])[1][0])]
    out[f'b_{name}_logratio_late_meanheads'] = float(np.nanmean(np.nanmean(g, 0)[comp]))
    out[f'b_{name}_dir_err_late_meanheads'] = float(np.nanmean(np.nanmean(e, 0)[comp]))
    out[f'b_{name}_norm_ratio_late_L22H16'] = float(np.exp(np.nanmean(g[:, 22, 16])))
gP = np.nanmean(lr(P)[:, late], 1); gY = np.nanmean(lr(Y)[:, late], 1); eP = np.nanmean(P[:, late][..., 4], 1); eY = np.nanmean(Y[:, late][..., 4], 1)


def removed(a, b, mask):           # share of the per-head excess a removed by b, paired by trace: 1 - b/a computed on trace means (ratio of means), SE by trace bootstrap
    rs = np.random.RandomState(0); ids = np.arange(a.shape[0]); v = []
    for _ in range(500):
        s = rs.choice(ids, len(ids)); v.append(1 - np.nanmean(b[s][:, mask]) / np.nanmean(a[s][:, mask]))
    return float(1 - np.nanmean(b[:, mask]) / np.nanmean(a[:, mask])), float(np.std(v))


gm = np.zeros((24, 32), bool); gm[22, 16] = True
pos = comp & (np.nanmean(gP, 0) > 0)       # heads with positive P log-norm growth
out['b_heads_P_norm_up'] = int(pos.sum())
out['b_removed_norm_logratio_L22H16'] = removed(gP, gY, gm)
out['b_removed_norm_logratio_posheads'] = removed(gP, gY, pos)
out['b_removed_norm_logratio_allcomp'] = removed(gP, gY, comp)
out['b_removed_dir_err_L22H16'] = removed(eP, eY, gm)
out['b_removed_dir_err_posheads'] = removed(eP, eY, pos)
out['b_removed_dir_err_allcomp'] = removed(eP, eY, comp)
# ---- (c) geometric vs linear on held-out traces (train = even traces, test = odd); per-head mean series of norm ratio nr(t)
nrP = np.exp(lr(P))[:, R >= sw]; tt = (R[R >= sw] - sw) / 1000.0
tr = np.arange(nI) % 2 == 0; te = ~tr
mtr = np.nanmean(nrP[tr], 0); res = []
cnt = dict(geo=0, lin=0, n=0)
sse = {}
for (j, h) in zip(*np.where(comp & (np.nanmean(gP, 0) > 0))):
    y = mtr[:, j, h]; k = ~np.isnan(y) & (tt > 0)
    a = np.sum((y[k] - 1) * tt[k]) / np.sum(tt[k] ** 2)                       # linear nr = 1 + a t
    b = np.sum(np.log(y[k]) * tt[k]) / np.sum(tt[k] ** 2)                     # geometric nr = exp(b t)
    yt = nrP[te][:, :, j, h]; kt = ~np.isnan(yt) & (tt[None, :] > 0)
    lin = np.log(np.maximum(1 + a * tt, 1e-6))[None, :]; geo = (b * tt)[None, :]
    el = np.nansum(np.where(kt, (np.log(yt) - lin) ** 2, 0)); eg = np.nansum(np.where(kt, (np.log(yt) - geo) ** 2, 0))
    cnt['n'] += 1; cnt['geo' if eg < el else 'lin'] += 1; sse[(int(j), int(h))] = (float(el), float(eg))
out['c_heads_tested'] = cnt['n']; out['c_geo_wins'] = cnt['geo']; out['c_lin_wins'] = cnt['lin']
if (22, 16) in sse: out['c_L22H16_sse_lin_geo_test_logspace'] = sse[(22, 16)]
out['c_total_sse_lin_geo'] = [float(sum(v[0] for v in sse.values())), float(sum(v[1] for v in sse.values()))]
# ---- clip share (Y and Ys / P-self: counted in the kernel, all tokens after the switch)
for t in ((f'{PF}_y1', 'DB7_y2') if PF == 'DB7' else (f'{PF}_y1',)):
    c = A[t][3]
    out[f'clip_share_{t}'] = float(c[..., 0].sum() / max(c[..., 1].sum(), 1)) if c.size else None
    if c.size: out[f'clip_share_{t}_L22H16'] = float(c[22, 16, 0] / max(c[22, 16, 1], 1))
# ---- rounding step (arm) median by width late
for name, X in (('P', P), ('Y', Y), ('F', None)):
    st = np.nanmean((X[:, late][..., 5] if X is not None else P[:, late][..., 6]), 1)
    out[f'step_late_median_{name}_by_width'] = {int(w_): float(np.nanmedian(np.nanmean(st, 0)[comp & (W == w_)])) for w_ in (2, 3, 4, 6, 8) if (comp & (W == w_)).any()}
# ---- (4) harm
import re
harm = {}
for tg, nm in (('y2', 'Ys'), ('y0', 'P'), ('y1', 'Y')):
    f = glob.glob(f'{od}/PLAN_{PF}_*_{tg}_sw{sw}.npz')
    if f:
        z = np.load(f[0]); jsd = z['jsd']; L = z['lens']; sub = int(z['sub'])
        harm[nm] = np.array([jsd[i, sw:L[i]][(np.arange(sw, L[i]) % sub) == 0].mean() for i in range(len(L))])
if 'P' in harm:
    out['d_jsd_P'] = [float(harm['P'].mean()), float(harm['P'].std(ddof=1) / np.sqrt(nI))]
    if 'Y' in harm:
        out['d_jsd_Y'] = [float(harm['Y'].mean()), float(harm['Y'].std(ddof=1) / np.sqrt(nI))]
        dd = harm['P'] - harm['Y']; out['d_jsd_P_minus_Y'] = [float(dd.mean()), float(dd.std(ddof=1) / np.sqrt(nI))]
    if 'Ys' in harm: out['d_jsd_Ys_minus_P_maxabs'] = float(np.abs(harm['Ys'] - harm['P']).max())
# ---- robust summaries: flagged heads = trace-level lower 95 % bound of the late mean log norm ratio of P above log 2
mP, hP, nP_ = tci(gP); mY, hY, _ = tci(gY)
flag = comp & (mP - hP > np.log(2)); out['r_flagged_heads_P_late_norm_ratio_gt2'] = int(flag.sum())
out['r_flagged_by_width'] = {int(w_): int((flag & (W == w_)).sum()) for w_ in (2, 3, 4, 6, 8)}
out['r_flagged_layers'] = sorted(set(int(j) for j in np.where(flag)[0]))
out['r_heads_Y_late_norm_ratio_gt2_lower95'] = int((comp & (mY - hY > np.log(2))).sum())
out['r_heads_Y_late_norm_ratio_gt2_in_P_flagged'] = int((flag & (mY - hY > np.log(2))).sum())
if flag.any():
    out['r_flagged_logratio_P_Y_mean'] = [float(mP[flag].mean()), float(mY[flag].mean())]
    out['r_flagged_removed_share_median_per_head'] = float(np.median(1 - mY[flag] / mP[flag]))
    out['r_flagged_dir_err_P_Y_median'] = [float(np.median(np.nanmean(eP, 0)[flag])), float(np.median(np.nanmean(eY, 0)[flag]))]
    out['r_flagged_scale_logratio_late_P_Y_median'] = [float(np.median(np.nanmean(np.nanmean(sr(P)[:, late], 1), 0)[flag])), float(np.median(np.nanmean(np.nanmean(sr(Y)[:, late], 1), 0)[flag]))]
nf = comp & ~flag
out['r_unflagged_logratio_median_P_Y'] = [float(np.median(mP[nf])), float(np.median(mY[nf]))]
out['r_unflagged_dir_err_median_P_Y'] = [float(np.median(np.nanmean(eP, 0)[nf])), float(np.median(np.nanmean(eY, 0)[nf]))]
out['r_allheads_dir_err_median_P_Y'] = [float(np.median(np.nanmean(eP, 0)[comp])), float(np.median(np.nanmean(eY, 0)[comp]))]
out['r_allheads_late_scale_logratio_median_P_Y'] = [float(np.median(np.nanmean(np.nanmean(sr(P)[:, late], 1), 0)[comp])), float(np.median(np.nanmean(np.nanmean(sr(Y)[:, late], 1), 0)[comp]))]
out['r_allheads_late_norm_logratio_median_P_Y'] = [float(np.median(mP[comp])), float(np.median(mY[comp]))]
fl = [(int(j), int(h)) for j, h in zip(*np.where(flag))]
out['c_flagged_heads'] = {f'{j}/{h}': dict(sse_lin=sse[(j, h)][0], sse_geo=sse[(j, h)][1]) for (j, h) in fl if (j, h) in sse}
out['c_flagged_geo_wins'] = int(sum(sse[x][1] < sse[x][0] for x in fl if x in sse)); out['c_flagged_n'] = int(sum(x in sse for x in fl))
# L22H16 growth factor between successive grid points (trace-median of the norm ratio)
nrm = np.nanmedian(np.exp(lr(P))[:, R >= sw][:, :, 22, 16], 0); out['r_L22H16_P_norm_ratio_median_by_rel'] = {int(r): float(v) for r, v in zip(R[R >= sw], nrm)}
out['r_L22H16_P_step_factor_per_grid'] = [float(x) for x in nrm[1:] / nrm[:-1]]
# per-trace L22H16: how many traces blow up (norm ratio > 10 at last common point)
lt = lr(P)[:, R >= sw][:, :, 22, 16]; out['r_L22H16_traces_with_ratio_gt10_at_8192'] = int(np.sum(lt[:, list(R[R >= sw]).index(8192)] > np.log(10))) if 8192 in R else None
# paired per-trace growth rates of the log scale / norm ratio of L22H16 between the first 3 grid points after the switch
json.dump(out, open(outp, 'w'), indent=1)
print(json.dumps(out, indent=1))
