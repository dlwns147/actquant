"""E-0128 p55: JSD cost menu C {2,3,4}: head-level (p51 cells + p55 width-3 head cells) and group-level (p47 + p52 width-3 group cells) DP at 7 MB / 9.09 MB (refs as p54).
usage (cwd E-0128, results/ local): python3 code/mkp55.py <outdir>  -> bits_JHC*/JGC*.npy, check55.json, cost_stats"""
import sys, os, json
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
sys.path.insert(0, 'code')
sys.argv = ['mkjoint12', 'results/p54/_calib6.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np, enc128 as E
n = M.n; hb = M.hb; FIX = M.QPH * n + 96
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
ld = lambda f: np.array(json.load(open(f))['per_item_whole'], float)
base = ld('results/p47/cells/PLAN_U_base_m1000_s128.json')
Z = np.load('results/p51/costs_p51.npz'); c = Z['jsd_h']; se = Z['jsd_se_h']          # cols 32,16,8,6,4,2
c3 = np.zeros(n); se3 = np.zeros(n)
for j in range(24):
    for h in range(32):
        x = ld(f'results/p55/cells/PLAN_H_st_{j}_{h}_3_m1000_s128.json') - base; c3[32 * j + h] = x.mean(); se3[32 * j + h] = x.std(ddof=1) / len(x) ** .5
raw = {4: c[:, 4], 3: c3, 2: c[:, 5]}; rse = {4: se[:, 4], 3: se3, 2: se[:, 5]}
stat = dict(frac_lt2se_w3=float((np.abs(c3) < 2 * se3).mean()), frac_lt2se_w4=float((np.abs(c[:, 4]) < 2 * se[:, 4]).mean()), frac_lt2se_w2=float((np.abs(c[:, 5]) < 2 * se[:, 5]).mean()),
    frac_neg_w3=float((c3 < 0).mean()), median_se3_e4=float(np.median(se3) * 1e4), median_cost_e4={w: float(np.median(raw[w]) * 1e4) for w in raw}, sum_clip_e4={w: float(np.maximum(raw[w], 0).sum() * 1e4) for w in raw},
    mono_raw=int(((raw[2] >= raw[3]) & (raw[3] >= raw[4])).sum()), n_c3_lt_c4=int((c3 < c[:, 4]).sum()), n_c3_gt_c2=int((c3 > c[:, 5]).sum()))
# 3 vs neighbours resolved? (paired differences not available per head beyond means; use se of each)
d34 = c3 - c[:, 4]; d23 = c[:, 5] - c3; stat['frac_c3_gt_c4_by_2se'] = float((d34 > 2 * np.hypot(se3, se[:, 4])).mean()); stat['frac_c2_gt_c3_by_2se'] = float((d23 > 2 * np.hypot(se3, se[:, 5])).mean())
# iso (cols 4,3,2; chain from 8,6 as in mkp51)
s = np.maximum(np.stack([c[:, 2], c[:, 3], c[:, 4], c3, c[:, 5]], 1), 0)
for k in range(1, 5): s[:, k] = np.maximum(s[:, k], s[:, k - 1])
hc = {4: s[:, 2], 3: s[:, 3], 2: s[:, 4]}
# group costs
G = np.load('results/p47/costs_p47.npz')['jsd_a']; bg = ld('results/p47/cells/PLAN_U_base_m1000_s128.json'); gc3 = np.zeros(96)
for j in range(24):
    for g in range(4): gc3[4 * j + g] = (ld(f'results/p52/cells/PLAN_U_st_{j}_{g}_3_m1000_s128.json') - bg).mean()
gs = np.maximum(np.stack([G[:, 2], G[:, 3], G[:, 4], gc3, G[:, 5]], 1), 0)
for k in range(1, 5): gs[:, k] = np.maximum(gs[:, k], gs[:, k - 1])
gcost = {4: gs[:, 2], 3: gs[:, 3], 2: gs[:, 4]}
np.savez(out + '/costs_p55.npz', c3=c3, se3=se3, head_iso=s, group_iso=gs)
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX); hist = lambda b: {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}
menu = [2, 3, 4]; units = np.array([hb(w) // 128 for w in menu]); REF = {'7': 6998368, '9p09': 9088096}; res = {'cost_stats': stat}
gw = lambda b: np.array([b[np.where(gid == g)[0][0]] for g in range(96)])
for tag, ref in REF.items():
    refm = min(ref, by(np.full(n, 4))); bu = (refm - FIX) // 128
    hm = np.stack([hc[w] for w in menu], 1); gm = np.stack([gcost[w] for w in menu], 1)
    for dec in range(80):
        ch = M.dp(hm, np.tile(units, (n, 1)), bu - dec)[0]; bH = np.array([menu[x] for x in ch])
        if by(bH) <= refm: break
    for dec in range(80):
        ch = M.dp(gm, np.tile(8 * units, (96, 1)), bu - dec)[0]; bG = np.array([menu[ch[gid[h]]] for h in range(n)])
        if by(bG) <= refm: break
    for nm, b in (('JHC', bH), ('JGC', bG)):
        np.save(f'{out}/bits_{nm}{tag}.npy', b)
        res[nm + tag] = dict(bytes=by(b), ref=ref, target=refm, hist=hist(b), pred_head_cost_e4=float(sum(hm[h, menu.index(int(b[h]))] for h in range(n)) * 1e4), pred_group_cost_e4=float(sum(gm[g, menu.index(int(gw(b)[g]))] for g in range(96)) * 1e4))
    res['JHC' + tag]['heads_differ_vs_JGC'] = int((bH != bG).sum()); res['JHC' + tag]['mixed_groups'] = int(sum(len(set(bH[gid == g].tolist())) > 1 for g in range(96)))
    for p in ('DC', 'DGC'):
        f = f'results/p54/bits_{p}{tag}.npy'
        if os.path.exists(f): res['JHC' + tag]['heads_differ_vs_' + p] = int((bH != np.load(f)).sum()); res['JGC' + tag]['heads_differ_vs_' + p] = int((bG != np.load(f)).sum())
for k, v in res.items(): print(k, json.dumps(v))
json.dump(res, open(out + '/check55.json', 'w'), indent=1)
