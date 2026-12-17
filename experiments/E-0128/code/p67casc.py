"""p67 cascade test on direct arm (numpy). usage: python3 code/p67casc.py  (cwd E-0128 on gs15)"""
import json, os, numpy as np
H = json.load(open('p67/heads.json')); HS = H['top64'] + H['rand32']
def rk(x):
    x = np.asarray(x, float); o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r
sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])
SEG = dict(whole=slice(0, 6656), last2048=slice(4608, 6656), first512=slice(0, 512))
def load(arm, seg):
    out = {}
    for h in HS:
        for w in (3, 8):
            t = f'H_{h//32}_{h%32}_{w}'
            if arm == 'L8k': x = np.load(f'p67/dcells_L8k_b0/PLAN_{t}_m1000_s128.npz')['jsd'][:, SEG[seg]].mean(1)
            else: x = np.array(json.load(open(f'p67/dcells_L2k/PLAN_{t}_m1000_s128.json'))['per_item_whole'])
            out[(h, w)] = x
    return out
R = {}
for arm, seg in (('L8k', 'whole'), ('L8k', 'last2048'), ('L8k', 'first512'), ('L2k', 'whole')):
    X = load(arm, seg); D3 = np.array([X[(h, 3)].mean() for h in HS]); D8 = np.array([X[(h, 8)].mean() for h in HS])
    ratio = D8 / D3
    # paired per-window z of D8 - D3 per head
    z = np.array([(X[(h, 8)] - X[(h, 3)]).mean() / ((X[(h, 8)] - X[(h, 3)]).std(ddof=1) / np.sqrt(len(X[(h, 3)]))) for h in HS])
    lay = np.array([h // 32 for h in HS])
    def eta2(v):
        g = v.mean(); ss = ((v - g) ** 2).sum(); sb = sum(((lay == l).sum()) * (v[lay == l].mean() - g) ** 2 for l in set(lay)); return float(sb / ss)
    # within-layer residual CV vs layer-mean
    r = dict(ratio_median=float(np.median(ratio)), ratio_q25=float(np.percentile(ratio, 25)), ratio_q75=float(np.percentile(ratio, 75)),
             frac_ratio_in_0p8_1p25=float(np.mean((ratio > .8) & (ratio < 1.25))), frac_D8_gt_D3=float(np.mean(D8 > D3)),
             frac_paired_diff_gt2se=float(np.mean(np.abs(z) > 2)), spearman_D3_D8=sp(D3, D8), D3_cv=float(D3.std() / D3.mean()),
             eta2_layer_D3=eta2(D3), eta2_layer_D8=eta2(D8), spearman_D3_layer=sp(D3, lay), n_layers=len(set(lay.tolist())),
             D3_min=float(D3.min()), D3_max=float(D3.max()), D3_median=float(np.median(D3)))
    # head-specific part: D3 vs D8 correlation after removing layer means
    r3 = D3 - np.array([D3[lay == l].mean() for l in lay]); r8 = D8 - np.array([D8[lay == l].mean() for l in lay])
    r['spearman_resid_D3_D8_within_layer'] = sp(r3, r8)
    R[f'{arm}_{seg}'] = r
    print(arm, seg, json.dumps(r))
json.dump(R, open('p67/casc.json', 'w'), indent=1)
