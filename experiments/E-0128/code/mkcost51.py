"""E-0128 p51 step 2 (container, cwd E-0128): head unit-cost table from p51/cells (+ pilot p51/cells_pilot for layer 0 group 0 where missing). cost = mean over the 128 windows of (JSD_unit - JSD_U_base) (paired, per_item_whole of strided128_p44, stride 128).
p51/costs_p51.npz: jsd_h [768,6] (widths 32,16,8,6,4,2; head index = 32 j + h), jsd_se_h, measured [768,6] bool (w16 = p47 group cost / 8, not measured). Also p47 group sums for comparison -> p51/costs_p51.json."""
import json, os, numpy as np
sys_path = None
U = json.load(open('p51/uplans_full/units_full.json')); Wi = {16: 1, 8: 2, 6: 3, 4: 4, 2: 5}
ld = lambda d, t: np.array(json.load(open(f'{d}/PLAN_{t}_m1000_s128.json'))['per_item_whole'], float)
base = ld('p47/cells', 'U_base'); n = 768; c = np.zeros((n, 6)); se = np.zeros((n, 6)); meas = np.zeros((n, 6), bool); miss = []
for tag, m in U.items():
    f = None
    for d in ('p51/cells', 'p51/cells_pilot'):
        if os.path.exists(f'{d}/PLAN_{tag}_m1000_s128.json'): f = d; break
    if f is None: miss.append(tag); continue
    x = ld(f, tag) - base; k = Wi[m['w']]; c[m['u'], k] = x.mean(); se[m['u'], k] = x.std(ddof=1) / len(x) ** .5; meas[m['u'], k] = True
print('missing', len(miss))
Z = np.load('p47/costs_p47.npz'); gj = Z['jsd_a']                                                          # [96,6] group p47 costs (raw, widths 32,16,8,6,4,2)
import sys; sys.path.insert(0, 'code'); import enc128 as E
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
for h in range(n): c[h, 1] = max(gj[gid[h], 1], 0) / 8; se[h, 1] = Z['jsd_se_a'][gid[h], 1] / 8                # width 16: group cost / 8
gs = np.zeros((96, 6)); 
for h in range(n): gs[gid[h]] += c[h]
res = {'missing': miss[:10], 'n_missing': len(miss)}
for w, k in Wi.items():
    ok = meas[:, k]
    res[f'w{w}'] = dict(measured=int(ok.sum()), frac_neg=float((c[ok, k] < 0).mean()) if ok.any() else None, frac_lt2se=float((np.abs(c[ok, k]) < 2 * se[ok, k]).mean()) if ok.any() else None, median_se_e4=float(np.median(se[ok, k]) * 1e4) if ok.any() else None,
                   median_cost_e4=float(np.median(c[ok, k]) * 1e4) if ok.any() else None, mean_cost_e4=float(c[ok, k].mean() * 1e4) if ok.any() else None,
                   sum_heads_over_group_ratio=float(np.maximum(gs[:, k], 0).sum() / max(np.maximum(gj[:, k], 0).sum(), 1e-12)))
np.savez('p51/costs_p51.npz', jsd_h=c, jsd_se_h=se, measured=meas, gid=gid); json.dump(res, open('p51/costs_p51.json', 'w'), indent=1); print(json.dumps(res, indent=1))
