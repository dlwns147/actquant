"""E-0139 p3 (CPU only): per-head replay/one-step price ratio (p1 prices.npz) vs 1 - a_h^2, a_h = exp(mean_t log a_t) from E-0138 gate tables.
usage: python3 ana139c.py <out.json>"""
import sys, json, numpy as np, torch
from scipy.stats import spearmanr, pearsonr, rankdata
R = '/SSD/actquant_rloop'
d = np.load(f'{R}/E-0139/out_full/prices.npz'); nt = d['ntok']
P = lambda k, b: np.mean([d[f'{k}_{b}'][i].ravel() / nt[i] for i in range(len(nt))], 0)
def mld(n): return np.asarray(torch.load(f'{R}/E-0138/{n}.pt', weights_only=False, map_location='cpu')['mean_logdecay'], dtype=np.float64).ravel()
SRC = {n: -np.expm1(2 * mld(n)) for n in ('C_ce24', 'A_wt2')}          # 1 - a^2
BANDS = [(0, 6), (6, 12), (12, 18), (18, 24)]; layer = np.repeat(np.arange(24), 32)
q = lambda x: [float(v) for v in np.percentile(x, [25, 50, 75])]
def partial_sp(x, y, z):
    x, y, z = map(rankdata, (x, y, z)); res = lambda a: a - np.polyval(np.polyfit(z, a, 1), z)
    return float(pearsonr(res(x), res(y))[0])
out = {}
for b in (2, 3):
    rep, one = P('rep', b), P('one', b); ratio = rep / one
    st, el = d[f'stuck_{b}'].sum(0).ravel(), d[f'elig_{b}'].sum(0).ravel(); stuck = st / np.maximum(el, 1)
    W = dict(ratio_pct=[float(v) for v in np.percentile(ratio, [0, 5, 25, 50, 75, 95, 100])], n_ratio_gt1=int((ratio > 1).sum()))
    for n, pred in SRC.items():
        res = np.log10(ratio / pred)
        W[n] = dict(pred_median=float(np.median(pred)), spearman=float(spearmanr(ratio, pred)[0]), pearson=float(pearsonr(ratio, pred)[0]),
                    pearson_log=float(pearsonr(np.log10(ratio), np.log10(pred))[0]), log10_res_q=q(res), frac_within_2x=float((np.abs(res) < np.log10(2)).mean()),
                    frac_within_10x=float((np.abs(res) < 1).mean()), frac_below=float((res < 0).mean()),
                    within_layer_spearman_mean=float(np.mean([spearmanr(ratio[layer == l], pred[layer == l])[0] for l in range(24)])),
                    bands={f'{lo}-{hi-1}': dict(res_q=q(res[(layer >= lo) & (layer < hi)]), spearman=float(spearmanr(ratio[(layer >= lo) & (layer < hi)], pred[(layer >= lo) & (layer < hi)])[0]),
                                                ratio_med=float(np.median(ratio[(layer >= lo) & (layer < hi)])), pred_med=float(np.median(pred[(layer >= lo) & (layer < hi)]))) for lo, hi in BANDS},
                    stuck_vs_res_spearman=float(spearmanr(stuck, res)[0]), stuck_vs_ratio_partial_given_pred=partial_sp(stuck, ratio, pred))
        i, j = 21 * 32 + 1, 21 * 32 + 29
        W[n]['L21'] = {f'h{h}': dict(rep=float(rep[k]), one=float(one[k]), ratio=float(ratio[k]), one_minus_a2=float(pred[k]), ratio_over_pred=float(ratio[k] / pred[k])) for h, k in ((1, i), (29, j))}
        W[n]['L21']['h1_over_h29'] = dict(measured=float(ratio[i] / ratio[j]), predicted=float(pred[i] / pred[j]))
    out[f'w{b}'] = W
# p2 state-read price L (layer 21), same quantity as p1 'rep' up to normalisation
g = np.load('results/p2/gram.npz'); L = g['L']; wd = [int(x) for x in g['widths']]
out['p2_L_over_ntok'] = {f'w{b}_h{h}': float(np.mean(L[:, wd.index(b), h] / g['ntok'])) for b in (2, 3) for h in (1, 29)}
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(json.dumps(out, indent=1))
