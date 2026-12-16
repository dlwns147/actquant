"""E-0128 p64 analysis (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128; numpy+scipy). usage: python3 code/p64ana.py [out.json]
gain[h,w] = mean_win(JSD(B2) - JSD(B2 with head h at w)), paired SE over the 128 windows. Cells: p64/cells128 (w 3,4,6,8; all 768 heads), p64/cells16 (w 3,4; even-index heads), groups G_<j>_<g>_<w> (12 groups, w 3,4).
Prints: coverage; fraction of gains < 2 SE (and p51 fp32-base cost fraction); monotonicity; Spearman vs Eq. 8 (p52/calib152.npz) and p51 head cost; stride 128 vs 16; additivity (sum of the 8 head gains vs group gain)."""
import json, sys, os
import numpy as np
def _rk(x):
    x = np.asarray(x, float); o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x): m = x == v; r[m] = r[m].mean()
    return r
def spearmanr(a, b): return (np.corrcoef(_rk(a), _rk(b))[0, 1],)
sys.path.insert(0, 'code'); import enc128 as E
E.set_ring('code/reservation.json'); rank = E.load_rank('results/calib128.npz'); n = 768
def load(d, S):
    f = lambda t: f'{d}/PLAN_{t}_m1000_s{S}.json'
    if not os.path.exists(f('B2')): return None
    base = np.array(json.load(open(f('B2')))['per_item_whole']); G = {}; Se = {}
    for j in range(24):
        for h in range(32):
            for w in (3, 4, 6, 8):
                if os.path.exists(f(f'H_{j}_{h}_{w}')):
                    x = base - np.array(json.load(open(f(f'H_{j}_{h}_{w}')))['per_item_whole']); G[(32 * j + h, w)] = x.mean(); Se[(32 * j + h, w)] = x.std(ddof=1) / np.sqrt(len(x))
    Gg = {}
    for j in (2, 6, 10, 14, 18, 22):
        for g in (0, 3):
            for w in (3, 4):
                if os.path.exists(f(f'G_{j}_{g}_{w}')): Gg[(j, g, w)] = (base - np.array(json.load(open(f(f'G_{j}_{g}_{w}')))['per_item_whole'])).mean()
    return dict(G=G, Se=Se, Gg=Gg, base=base.mean())
R = {}; A = load('p64/cells128', 128); B = load('p64/cells16', 16)
for nm, X in (('s128', A), ('s16', B)):
    if X is None: continue
    R[nm] = dict(base_jsd=float(X['base']), n_cells={w: sum(1 for k in X['G'] if k[1] == w) for w in (3, 4, 6, 8)})
    for w in (3, 4, 6, 8):
        ks = [k for k in X['G'] if k[1] == w]
        if ks: R[nm][f'w{w}'] = dict(frac_lt_2se=float(np.mean([abs(X['G'][k]) < 2 * X['Se'][k] for k in ks])), frac_neg=float(np.mean([X['G'][k] < 0 for k in ks])), median_gain=float(np.median([X['G'][k] for k in ks])), median_se=float(np.median([X['Se'][k] for k in ks])))
if A:
    G = A['G']; hs = [h for h in range(n) if all((h, w) in G for w in (3, 4, 6, 8))]; R['n_heads_complete'] = len(hs)
    if hs:
        g = np.array([[G[(h, w)] for w in (3, 4, 6, 8)] for h in hs])
        R['monotone'] = dict(g4_ge_g3=float((g[:, 1] >= g[:, 0]).mean()), g3_ge_0=float((g[:, 0] >= 0).mean()), g6_ge_g4=float((g[:, 2] >= g[:, 1]).mean()), g8_ge_g6=float((g[:, 3] >= g[:, 2]).mean()), full_chain=float(((g[:, 0] >= 0) & (np.diff(g, axis=1) >= 0).all(1)).mean()))
        Z = np.load('p52/calib152.npz'); W7 = [int(x) for x in Z['widths']]; c = Z['cost'].astype(float); P = np.load('p51/costs_p51.npz')['jsd_h']      # p51 cols 32,16,8,6,4,2
        for i, w in enumerate((3, 4, 6, 8)):
            eq8 = c[hs, 0] - c[hs, W7.index(w)]; sp = {2: 5, 4: 4, 6: 3, 8: 2}.get(w)
            R[f'spearman_w{w}'] = dict(eq8=float(spearmanr(g[:, i], eq8)[0]), p51=float(spearmanr(g[:, i], (P[hs, 5] - P[hs, sp]))[0]) if sp else None)
    if B:
        for w in (3, 4):
            ks = [h for h in range(n) if (h, w) in G and (h, w) in B['G']]
            if len(ks) > 10: R[f'agree128v16_w{w}'] = dict(n=len(ks), spearman=float(spearmanr([G[(h, w)] for h in ks], [B['G'][(h, w)] for h in ks])[0]), ratio_median=float(np.median([B['G'][(h, w)] / G[(h, w)] for h in ks if G[(h, w)] > 0])))
    ad = []
    for (j, gq, w), gg in A['Gg'].items():
        hh = [32 * j + int(x) for x in rank[j, gq * 8:(gq + 1) * 8]]
        if all((h, w) in G for h in hh): ad.append((j, gq, w, float(sum(G[(h, w)] for h in hh)), float(gg)))
    R['additivity'] = [dict(j=a, g=b, w=w, sum_head_gain=s, group_gain=q, ratio=(s / q if q else None)) for a, b, w, s, q in ad]
print(json.dumps(R, indent=1)); json.dump(R, open(sys.argv[1] if len(sys.argv) > 1 else 'p64/ana.json', 'w'), indent=1)
