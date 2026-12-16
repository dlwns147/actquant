"""E-0128 p65 analysis (login node, numpy). usage: python3 code/ana_p65.py [out.json]. Reads /data-store1/.../E-0128/p65/cells_s16_<i>/PLAN_<tag>_m1000_s16.json (per_item_whole, 128 windows), paired diff vs U_base.
Writes costs_p65.npz (mean, se per group x width 2,3,4,6,8) and stats json: fraction |mean| < 2 SE, monotonicity, Spearman vs p62 stride-1 (48 groups, widths 2,3,4) and vs Eq. 8 (diagnostic)."""
import json, os, sys, glob
import numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128'; P65 = f'{A}/p65'; P61 = f'{A}/p61'; WS = (2, 3, 4, 6, 8)
def ld(f): return np.array(json.load(open(f))['per_item_whole'], float) if os.path.exists(f) else None
def c65(tag):
    for f in glob.glob(f'{P65}/cells_s16_*/PLAN_{tag}_m1000_s16.json'): return ld(f)
base = c65('U_base'); mean = np.full((96, 5), np.nan); se = np.full((96, 5), np.nan)
for g in range(96):
    for i, w in enumerate(WS):
        c = c65(f'U_st_{g // 4}_{g % 4}_{w}')
        if c is not None: x = c - base; mean[g, i] = x.mean(); se[g, i] = x.std(ddof=1) / len(x) ** .5
assert not np.isnan(mean).any(), f'missing cells: {int(np.isnan(mean).sum())}'
rk = lambda x: np.argsort(np.argsort(x)).astype(float); sp = lambda x, y: float(np.corrcoef(rk(x), rk(y))[0, 1])
Z = np.load(f'{P61}/calib161.npz'); DS = [int(x) for x in Z['Ds']]; W161 = [int(x) for x in Z['widths']]; di = DS.index(128)
sys.path.insert(0, 'code'); import enc128 as E
n = 768; rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
def gsum(x):
    x = x.reshape(*x.shape[:-2], n); y = np.zeros((*x.shape[:-1], 96))
    for h in range(n): y[..., gid[h]] += x[..., h]
    return y
b161 = {w: gsum(Z['cw_ref'][:, di, :, :, i]).mean(0) * 0.125 / 128 for i, w in enumerate(W161)}
def s1(tag):
    o = np.full(128, np.nan)
    for h in range(4):
        x = ld(f'{P61}/cells_D128_s1_b{h}/PLAN_{tag}_m1000_s1.json')
        if x is None: return None
        o[h::4] = x
    return o
b1 = s1('U_base'); a1 = {w: np.full(96, np.nan) for w in (2, 3, 4)}
for g in range(96):
    for w in (2, 3, 4):
        c = s1(f'U_st_{g // 4}_{g % 4}_{w}')
        if c is not None: a1[w][g] = (c - b1).mean()
st = dict(n_cells=int(mean.size), per_width={})
for i, w in enumerate(WS):
    m, s = mean[:, i], se[:, i]; d = dict(mean_e4=float(m.mean() * 1e4), median_e4=float(np.median(m) * 1e4), median_se_e4=float(np.median(s) * 1e4), frac_under_2se=float((m < 2 * s).mean()), frac_neg=float((m < 0).mean()))
    if w in a1:
        k = ~np.isnan(a1[w]); d['n_shared'] = int(k.sum()); d['spearman_vs_p62_stride1'] = sp(m[k], a1[w][k]); d['ratio_vs_stride1_median'] = float(np.median(m[k] / np.maximum(a1[w][k], 1e-12)))
    if w in b161: d['spearman_vs_eq8_96'] = sp(m, b161[w])
    st['per_width'][w] = d
# monotonicity: cost should satisfy 8<=6<=4<=3<=2 ; order columns by width descending
o = mean[:, [4, 3, 2, 1, 0]]; so = se[:, [4, 3, 2, 1, 0]]; viol = o[:, 1:] < o[:, :-1]; sig = (o[:, :-1] - o[:, 1:]) > 2 * np.sqrt(so[:, 1:] ** 2 + so[:, :-1] ** 2)
st['monotone'] = dict(pairs=['8->6', '6->4', '4->3', '3->2'], frac_violations=[float(v) for v in viol.mean(0)], n_violations_over_2se=[int(v) for v in sig.sum(0)], groups_fully_monotone=int((~viol.any(1)).sum()))
iso = np.maximum(mean[:, [4, 3, 2, 1, 0]], 0)
for k in range(1, 5): iso[:, k] = np.maximum(iso[:, k], iso[:, k - 1])
st['frac_cells_changed_by_clip_isotonic'] = float((np.abs(iso - mean[:, [4, 3, 2, 1, 0]]) > 0).mean())
np.savez(f'{P65}/costs_p65.npz', mean=mean, se=se, widths=np.array(WS)); np.savez('results/p65_costs.npz', mean=mean, se=se, widths=np.array(WS), iso=iso[:, ::-1])
out = sys.argv[1] if len(sys.argv) > 1 else 'results/probes/p65_ana.json'; json.dump(st, open(out, 'w'), indent=1); print(json.dumps(st, indent=1))
