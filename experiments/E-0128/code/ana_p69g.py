"""E-0128 p69 grid analysis (login node, numpy). usage: python3 code/ana_p69g.py <cells dir with PLAN_S_<j>_<h>_<w>_m1000_s128.json [+ PLAN_G_<j>_<g>_<w>...]> <out dir>
cost(head,w) = mean over windows of JSD(ref, cell) (last 512 tokens; ref = same path, all-fp32 state, fp32 compute, W4 weights). SE = std/sqrt(n windows).
Writes <out>/costs69.npz (mean, se [768,5] widths 2,3,4,6,8, meas mask) and <out>/stats69.json: resolution (frac > 2 SE, per width / layer group), monotonicity, additivity on G cells,
Spearman vs Eq. 8 (calib161 cw_ref D=128, widths in calib161 only), vs p65 group costs (sum of head costs per group, 96 groups), vs p51 head costs (measured mask; columns assumed [.,.,8,6,4,2] as p47)."""
import sys, os, json, glob
import numpy as np
cd, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); WS = (2, 3, 4, 6, 8); n = 768
def ld(tag):
    f = f'{cd}/PLAN_{tag}_m1000_s128.json'
    return np.array(json.load(open(f))['per_item'], float) if os.path.exists(f) else None
mean = np.full((n, 5), np.nan); se = np.full((n, 5), np.nan); W = {}
for h in range(n):
    for i, w in enumerate(WS):
        x = ld(f'S_{h // 32}_{h % 32}_{w}')
        if x is not None: mean[h, i] = x.mean(); se[h, i] = x.std(ddof=1) / len(x) ** .5; W[(h, w)] = x
meas = ~np.isnan(mean); np.savez(f'{out}/costs69.npz', mean=mean, se=se, meas=meas)
rk = lambda x: np.argsort(np.argsort(x)).astype(float); sp = lambda x, y: float(np.corrcoef(rk(x), rk(y))[0, 1]) if len(x) > 2 else None
st = dict(n_cells=int(meas.sum()), n_windows=int(len(next(iter(W.values()))) if W else 0), per_width={}, per_layer_group={})
z = mean / se
for i, w in enumerate(WS):
    m = meas[:, i]
    if m.any(): st['per_width'][w] = dict(n=int(m.sum()), mean_e6=float(mean[m, i].mean() * 1e6), median_e6=float(np.median(mean[m, i]) * 1e6), median_z=float(np.median(z[m, i])), frac_over_2se=float((z[m, i] > 2).mean()), frac_over_3se=float((z[m, i] > 3).mean()))
for lo in range(0, 24, 6):
    sl = np.arange(lo * 32, (lo + 6) * 32); m = meas[sl]
    if m.any(): st['per_layer_group'][f'layers{lo}-{lo + 5}'] = {w: dict(median_z=float(np.median(z[sl][:, i][m[:, i]])), frac_over_2se=float((z[sl][:, i][m[:, i]] > 2).mean())) for i, w in enumerate(WS) if m[:, i].any()}
full = meas.all(1)                                              # monotone: cost non-increasing in width (2 >= 3 >= 4 >= 6 >= 8)
d = np.diff(mean[full], axis=1)
st['monotone'] = dict(n_heads=int(full.sum()), all_monotone=float((d <= 0).all(1).mean()) if full.any() else None, pair_violations={f'{WS[k]}->{WS[k + 1]}': float((d[:, k] > 0).mean()) for k in range(4)} if full.any() else None)
if full.any():
    vs = [(se[full][:, k] ** 2 + se[full][:, k + 1] ** 2) ** .5 for k in range(4)]
    st['monotone']['violations_over_2se_unpaired'] = {f'{WS[k]}->{WS[k + 1]}': float((d[:, k] > 2 * vs[k]).mean()) for k in range(4)}
# additivity: G_<j>_<g>_<w> vs sum of its 8 heads (paired by window)
sys.path.insert(0, 'code'); import enc128 as E
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
add = []
for f in sorted(glob.glob(f'{cd}/PLAN_G_*_m1000_s128.json')):
    _, j, g, w = os.path.basename(f).split('_m1000')[0][5:].split('_'); j, g, w = int(j), int(g), int(w)
    G = np.array(json.load(open(f))['per_item'], float); hs = [j * 32 + int(x) for x in rank[j, g * 8:(g + 1) * 8]]
    if all((h, w) in W for h in hs):
        S = sum(W[(h, w)] for h in hs); df = G - S; add.append(dict(group=4 * j + g, w=w, group_e6=float(G.mean() * 1e6), sumheads_e6=float(S.mean() * 1e6), ratio=float(G.mean() / S.mean()), diff_z=float(df.mean() / (df.std(ddof=1) / len(df) ** .5))))
st['additivity'] = dict(cells=add, median_ratio=float(np.median([a['ratio'] for a in add])) if add else None, frac_within_2se=float(np.mean([abs(a['diff_z']) < 2 for a in add])) if add else None)
# Spearman vs Eq. 8 / p65 groups / p51 heads
Z = np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128/p61/calib161.npz'); DS = [int(x) for x in Z['Ds']]; W161 = [int(x) for x in Z['widths']]; di = DS.index(128)
st['spearman_eq8'] = {}
for i161, w in enumerate(W161):
    if w in WS and meas[:, WS.index(w)].all():
        e = Z['cw_ref'][:, di, :, :, i161].mean(0).reshape(-1); st['spearman_eq8'][w] = sp(e, mean[:, WS.index(w)])
Z65 = np.load('results/p65/costs_p65.npz'); st['spearman_p65_groups'] = {}
for i, w in enumerate(WS):
    if meas[:, i].all():
        gs = np.zeros(96)
        for h in range(n): gs[gid[h]] += max(mean[h, i], 0)
        st['spearman_p65_groups'][w] = sp(Z65[f'c{w}'], gs)
Z51 = np.load('results/p51/costs_p51.npz'); c51 = {2: 5, 4: 4, 6: 3, 8: 2}; st['spearman_p51_heads'] = {}
for w, c in c51.items():
    i = WS.index(w); m = Z51['measured'][:, c] & meas[:, i]
    if m.sum() > 10: st['spearman_p51_heads'][w] = dict(n=int(m.sum()), rho=sp(Z51['jsd_h'][m, c], mean[m, i]))
json.dump(st, open(f'{out}/stats69.json', 'w'), indent=1); print(json.dumps(st, indent=1)[:6000])
