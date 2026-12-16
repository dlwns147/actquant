"""E-0128 p51 cost-table analysis (container cwd E-0128, env128g): head vs group costs, Spearman, plan differences. -> p51/cost_ana.json"""
import json, numpy as np
from scipy.stats import spearmanr
Z = np.load('p51/costs_p51.npz'); c = Z['jsd_h']; se = Z['jsd_se_h']; gid = Z['gid']; Wi = {16: 1, 8: 2, 6: 3, 4: 4, 2: 5}
G = np.load('p47/costs_p47.npz')['jsd_a']; out = {}
for w, k in Wi.items():
    gs = np.zeros(96); gse = np.zeros(96)
    for h in range(768): gs[gid[h]] += max(c[h, k], 0); gse[gid[h]] += se[h, k] ** 2
    gc = np.maximum(G[:, k], 0); r = dict(spearman_groupsum_vs_p47=float(spearmanr(gs, gc)[0]), sum_heads_clipped_e4=float(gs.sum() * 1e4), sum_p47_groups_clipped_e4=float(gc.sum() * 1e4),
        head_top10pct_share=float(np.sort(np.maximum(c[:, k], 0))[::-1][:77].sum() / max(np.maximum(c[:, k], 0).sum(), 1e-12)))
    if w != 16:
        ok = np.abs(c[:, k]) >= 2 * se[:, k]; r.update(frac_resolved_2se=float(ok.mean()), frac_pos_resolved=float(((c[:, k] > 2 * se[:, k])).mean()), n_pos_resolved=int((c[:, k] > 2 * se[:, k]).sum()), frac_neg=float((c[:, k] < 0).mean()), median_se_e4=float(np.median(se[:, k]) * 1e4))
        # within-group heterogeneity: share of groups whose heads span > 5x in clipped cost
        het = []; 
        for g in range(96):
            v = np.maximum(c[gid == g, k], 0); het.append(float(v.max() / max(np.median(v), 1e-9)))
        r['median_group_max_over_median_head'] = float(np.median(het))
    out[f'w{w}'] = r
P = json.load(open('p51/pilot_result.json'))['out']; out['pilot'] = {w: dict(frac_lt2se=P[w]['frac_lt2se'], sum_heads_e4=P[w]['sum_heads_e4'], group_p47_e4=P[w]['group_p47_e4']) for w in P}
H = np.load('p51/plans_h/bits_AH82s.npy'); J = np.load('p51/plans_h/bits_AHJ82s.npy'); dg = np.load('results/p27plans/bits_DG82.npy') if False else None
import os
aq = np.load('p47/plans_s/bits_AQ.npy'); aqj = np.load('p47/plans_j/bits_AQJ82.npy')
out['plans'] = dict(AH82s_vs_AQ82s_heads_differ=int((H != aq).sum()), AHJ82s_vs_AQJ82s_heads_differ=int((J != aqj).sum()), AH82s_hist={int(w): int((H == w).sum()) for w in (2, 4, 6, 8, 16, 32)}, AQ82s_hist={int(w): int((aq == w).sum()) for w in (2, 4, 6, 8, 16, 32)},
    AHJ82s_hist={int(w): int((J == w).sum()) for w in (2, 4, 6, 8, 16, 32)}, AQJ82s_hist={int(w): int((aqj == w).sum()) for w in (2, 4, 6, 8, 16, 32)})
json.dump(out, open('p51/cost_ana.json', 'w'), indent=1); print(json.dumps(out, indent=1))
