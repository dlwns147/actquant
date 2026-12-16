"""E-0128 p52 step 7: JSD group-DP plans (96 groups), menu A {2,4,6,8} vs menu B {2,3,4,6,8}, 7 MB and 9.09 MB (ref bytes = p52 gradient plans' refs 6,998,368 / 9,088,096; DP = largest solution <= ref).
Cost = p47 chunked-JSD group table (p47/costs_p47.npz jsd_a, widths 32,16,8,6,4,2) + width-3 cells (p52/cells, minus p47 U_base), noise handling of mkp44.jsd_cost (clip>=0, isotonic in width 8<=6<=4<=3<=2).
usage (cwd E-0128, local, results/ holds p47 + p52 files): python3 code/mkp52j.py <outdir>"""
import sys, os, json
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
sys.argv = ['mkjoint12', 'results/p52/_calib6.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
n = M.n; hb = M.hb; FIX = M.QPH * n + 96
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
ld = lambda f: np.array(json.load(open(f))['per_item_whole'], float)
base = ld('results/p47/cells/PLAN_U_base_m1000_s128.json'); Z = np.load('results/p47/costs_p47.npz'); a = Z['jsd_a']
c3 = np.zeros(96); se3 = np.zeros(96)
for j in range(24):
    for g in range(4):
        x = ld(f'results/p52/cells/PLAN_U_st_{j}_{g}_3_m1000_s128.json') - base; c3[4 * j + g] = x.mean(); se3[4 * j + g] = x.std(ddof=1) / len(x) ** .5
raw = {2: a[:, 5], 3: c3, 4: a[:, 4], 6: a[:, 3], 8: a[:, 2]}
s = np.maximum(np.stack([raw[w] for w in (8, 6, 4, 3, 2)], 1), 0)          # cols 8,6,4,3,2
for k in range(1, 5): s[:, k] = np.maximum(s[:, k], s[:, k - 1])
cost = {w: s[:, i] for i, w in enumerate((8, 6, 4, 3, 2))}
stat = dict(median_raw_e4={w: float(np.median(raw[w]) * 1e4) for w in raw}, sum_clip_e4={w: float(np.maximum(raw[w], 0).sum() * 1e4) for w in raw}, frac_neg={w: float((raw[w] < 0).mean()) for w in raw},
            median_se3_e4=float(np.median(se3) * 1e4), n_groups_c3_between_raw=int(((raw[2] >= raw[3]) & (raw[3] >= raw[4])).sum()), n_c3_lt_c4_raw=int((raw[3] < raw[4]).sum()), n_c3_gt_c2_raw=int((raw[3] > raw[2]).sum()))
np.savez(out + '/costs_p52j.npz', c3=c3, se3=se3, iso=s)
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX); hist = lambda b: {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}
gw = lambda b: np.array([b[np.where(gid == g)[0][0]] for g in range(96)])
MENUS = {'A': [2, 4, 6, 8], 'B': [2, 3, 4, 6, 8]}; REF = {'7': 6998368, '9p09': 9088096}; res = {'cost_stats': stat}
for tag, ref in REF.items():
    for mn, menu in MENUS.items():
        gc = np.stack([cost[w] for w in menu], 1); units = np.array([hb(w) // 128 for w in menu]); bu = (ref - FIX) // 128
        for dec in range(0, 80):
            ch = M.dp(gc, np.tile(8 * units, (96, 1)), bu - dec)[0]; b = np.array([menu[ch[gid[h]]] for h in range(n)])
            if by(b) <= ref: break
        nm = f'J{mn}{tag}'; np.save(f'{out}/bits_{nm}.npy', b)
        r = dict(bytes=by(b), rel_ref=by(b) / ref - 1, hist=hist(b), pooled_cost_e4=float(sum(gc[g, menu.index(int(gw(b)[g]))] for g in range(96)) * 1e4))
        for gn in ('DG' + mn + tag,):
            g = np.load(f'results/p52/bits_{gn}.npy'); r['vs_' + gn] = dict(groups_differ=int((gw(b) != gw(g)).sum()), heads_differ=int((b != g).sum()))
        res[nm] = r; print(nm, json.dumps(r))
json.dump(res, open(out + '/check52j.json', 'w'), indent=1)
