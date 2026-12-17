"""E-0128 p69: head-DP state plans from the p69 grid costs only (A432: W4 weights, fp32 compute, single-head JSD vs fp32-state reference, 64 windows). Menu {2,3,4,6,8}, refs 6,998,368 / 9,088,096 (DP = largest solution <= ref).
H  = head costs as measured (clip >= 0, isotonic: cost non-increasing in width via running min from width 2 up).  HG = H rescaled per (p65 group, width) so the group sum equals the p65 group cost (G-56; p65 costs clip + isotonic).
usage (cwd E-0128, login node, OMP_NUM_THREADS=8): python3 code/mkp69dp.py <costs69.npz> <outdir>"""
import sys, os, json
cz, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
sys.argv = ['mkjoint12', 'results/p52/_calib6.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
n = M.n; hb = M.hb; FIX = M.QPH * n + 96
Z = np.load(cz); assert Z['meas'].all(), 'grid incomplete'
c = np.maximum(Z['mean'], 0)
for k in range(1, 5): c[:, k] = np.minimum(c[:, k], c[:, k - 1])
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
Z65 = np.load('results/p65/costs_p65.npz'); G65 = np.stack([Z65[f'c{w}'] for w in (2, 3, 4, 6, 8)], 1)          # [96,5] clip+isotonic already (mkp65)
cg = np.zeros((96, 5))
for h in range(n): cg[gid[h]] += c[h]
scale = np.where(cg > 0, G65 / np.maximum(cg, 1e-30), 1.0); cHG = c * scale[gid]
menu = [2, 3, 4, 6, 8]; units = np.array([hb(w) // 128 for w in menu])
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX); hist = lambda b: {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}
res = dict(group_scale_median={w: float(np.median(scale[:, i])) for i, w in enumerate(menu)}, p65_over_head_sum_total={w: float(G65[:, i].sum() / max(cg[:, i].sum(), 1e-30)) for i, w in enumerate(menu)}); old = {'7': 'DB7', '9p09': 'DB9p09'}
for kind, cost in (('H', c), ('HG', cHG)):
    for tag, ref in {'7': 6998368, '9p09': 9088096}.items():
        bu = (ref - FIX) // 128
        for dec in range(0, 200):
            ch = M.dp(cost, np.tile(units, (n, 1)), bu - dec)[0]; b = np.array([menu[x] for x in ch])
            if by(b) <= ref: break
        nm = kind + tag; np.save(f'{out}/bits_{nm}.npy', b); o = np.load(f'results/p52/bits_{old[tag]}.npy')
        res[nm] = dict(bytes=by(b), rel_ref=by(b) / ref - 1, hist=hist(b), hist_gradDB=hist(o), heads_differ_from_gradDB=int((b != o).sum()), heads_differ_from_RG=int((b != np.load(f'results/p66dp/bits_RG{tag}.npy')).sum()),
                       heads_differ_from_JD=int((b != np.load(f'results/p64/dp/bits_JD{tag}.npy')).sum()), pooled_cost_e6=float(sum(cost[h, menu.index(int(b[h]))] for h in range(n)) * 1e6))
        print(nm, json.dumps(res[nm]))
json.dump(res, open(out + '/check69.json', 'w'), indent=1)
