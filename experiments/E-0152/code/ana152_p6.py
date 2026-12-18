"""E-0152 p6: T_ij = J_ij - M_i (l_i<l_j) vs D_j. Reads cached p5 block npz (argv[1] dir), writes results/p6_results.json. CPU numpy."""
import os; os.environ['OMP_NUM_THREADS'] = '1'
import sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr, pearsonr
from ana152_p3 import R
NX, NB = 24, 14
PAIRS = [(i, j) for i in range(NX) for j in range(i + 1, NX)]
z = np.load(f'{sys.argv[1]}/p5_blocks.npz'); J, M, JBR, JAR = z['J'], z['M'], z['JBR'], z['JAR']
fx = json.load(open(f'{R}/forecasts.json'))['exchanges']
lay = np.array([min(e['up']['layer'], e['down']['layer']) for e in fx])
rng = np.random.default_rng(1526)
# oriented pairs: e (earlier), l (later), strict l_e<l_l ; map to J index
pi = []; E = []; Lt = []
for p, (i, k) in enumerate(PAIRS):
    if lay[i] < lay[k]: pi.append(p); E.append(i); Lt.append(k)
    elif lay[k] < lay[i]: pi.append(p); E.append(k); Lt.append(i)
pi, E, Lt = map(np.array, (pi, E, Lt)); NP = len(pi)
wins = dict(all=np.arange(NB), early=np.arange(4), late=np.arange(8, 14))
HALF = (np.arange(0, 7), np.arange(8, 14))   # block 7 dropped
out = dict(n_oriented_pairs=int(NP), n_equal_layer_excluded=len(PAIRS) - int(NP), res={}, rel={}, sep={}, stop={})
def Tb(w): return J[w][pi] - M[w][E]                   # [pair, block]
def Db(w): return JBR[w] - JAR[w][None]                # [swap, block]
def jmean(Tp, cnt=None):
    """mean over i for each j -> vector over swaps (nan if none)"""
    s = np.zeros(NX); c = np.zeros(NX); np.add.at(s, Lt, Tp); np.add.at(c, Lt, 1)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)
def slope(Tp):
    """within-j slope of T on l_i (pooled, j-demeaned)"""
    x = lay[E].astype(float); xs = np.zeros(NX); ys = np.zeros(NX); c = np.zeros(NX)
    np.add.at(xs, Lt, x); np.add.at(ys, Lt, Tp); np.add.at(c, Lt, 1)
    xd = x - (xs / np.maximum(c, 1))[Lt]; yd = Tp - (ys / np.maximum(c, 1))[Lt]
    return float((xd * yd).sum() / (xd ** 2).sum())
for w, un in enumerate(('doc1', 'doc2')):
    T = Tb(w); D = Db(w); out['res'][un] = {}
    # step 1: r>1 pairs (T<0) on all blocks
    Tm = T.mean(1); neg = Tm < 0
    Dj = D.mean(1)[Lt]; DjSE = None
    out['res'][un]['neg_T'] = dict(n=int(neg.sum()), meanT=float(Tm[neg].mean()) if neg.any() else None, meanDj=float(Dj[neg].mean()) if neg.any() else None,
        corr_T_Dj_negpairs=float(spearmanr(Tm[neg], Dj[neg])[0]) if neg.sum() > 3 else None, frac_Dj_neg=float((Dj[neg] < 0).mean()) if neg.any() else None,
        meanT_pos=float(Tm[~neg].mean()), meanDj_pos=float(Dj[~neg].mean()))
    for wn, bl in wins.items():
        Tw = T[:, bl]; Dw = D[:, bl]; r = {}
        # pair-level bias: mean over pairs of (T - D_j) per block, then SE over blocks
        diff_b = (Tw - Dw[Lt]).mean(0); r['bias_T_minus_D'] = float(diff_b.mean()); r['bias_SE_blocks'] = float(diff_b.std(ddof=1) / np.sqrt(len(bl)))
        r['bias_over_SE'] = r['bias_T_minus_D'] / r['bias_SE_blocks']
        Tb_m = Tw.mean(0); Db_m = Dw[np.unique(Lt)].mean(0)
        r['meanT'] = float(Tw.mean()); r['meanT_SE'] = float(Tw.mean(0).std(ddof=1) / np.sqrt(len(bl)))
        js = np.unique(Lt); r['meanD_sameJ'] = float(Dw[js].mean()); r['meanD_all_swaps'] = float(Dw.mean()); r['meanD_SE'] = float(Dw[js].mean(0).std(ddof=1) / np.sqrt(len(bl)))
        # slope on l_i: blocks bootstrap and swap bootstrap
        sl = slope(Tw.mean(1)); r['slope_T_on_li'] = sl
        sb = [slope(Tw[:, rng.choice(len(bl), len(bl))].mean(1)) for _ in range(2000)]
        r['slope_SE_blocks'] = float(np.std(sb, ddof=1))
        ss = []
        Tp = Tw.mean(1)
        for _ in range(2000):
            c = np.bincount(rng.integers(0, NX, NX), minlength=NX).astype(float); wt = c[E] * c[Lt]
            if wt.sum() == 0: continue
            x = lay[E].astype(float); xs = np.zeros(NX); ys = np.zeros(NX); cc = np.zeros(NX)
            np.add.at(xs, Lt, wt * x); np.add.at(ys, Lt, wt * Tp); np.add.at(cc, Lt, wt)
            ok = cc[Lt] > 0; xd = x - xs[Lt] / np.maximum(cc[Lt], 1e-12); yd = Tp - ys[Lt] / np.maximum(cc[Lt], 1e-12)
            ss.append(float((wt * xd * yd).sum() / (wt * xd ** 2).sum()))
        r['slope_SE_swaps'] = float(np.std(ss, ddof=1)); r['slope_over_SE_max'] = abs(sl) / max(r['slope_SE_blocks'], r['slope_SE_swaps'])
        r['slope_scale'] = 'T per layer of l_i; mean T=%.2e' % Tw.mean()
        # step 3 per-swap
        tj = jmean(Tw.mean(1)); ok = ~np.isnan(tj); dj = Dw.mean(1)
        r['n_j'] = int(ok.sum()); r['meanT_j'] = float(tj[ok].mean()); r['meanD_j'] = float(dj[ok].mean())
        r['centred_rmse'] = float(np.sqrt((((tj[ok] - tj[ok].mean()) - (dj[ok] - dj[ok].mean())) ** 2).mean())); r['sd_D_j'] = float(dj[ok].std(ddof=1)); r['sd_T_j'] = float(tj[ok].std(ddof=1))
        r['spearman_Tj_Dj'] = float(spearmanr(tj[ok], dj[ok])[0]); r['pearson_Tj_Dj'] = float(pearsonr(tj[ok], dj[ok])[0])
        # per-block SE of D_j for scale
        r['median_blockSE_D_j'] = float(np.median(Dw[js].std(1, ddof=1) / np.sqrt(len(bl))))
        out['res'][un][wn] = r
    # step 4 separated blocks (window all)
    out['sep'][un] = {}
    for nm, (tr, te) in (('first->second', HALF), ('second->first', HALF[::-1])):
        Ttr = T[:, tr].mean(1); tj = jmean(Ttr); ok = ~np.isnan(tj); idx = np.where(ok)[0]
        Dtr = D[:, tr].mean(1); Dte = D[:, te].mean(1)
        pred_T = tj[idx]; pred_c = np.full(len(idx), Dtr[idx].mean()); tgt = Dte[idx]
        mse = lambda p, t: ((p - t) ** 2)
        eT, e0, ec = mse(pred_T, tgt), mse(0 * tgt, tgt), mse(pred_c, tgt)
        bs0 = []; bsc = []
        for _ in range(4000):
            s = rng.integers(0, len(idx), len(idx)); bs0.append(eT[s].mean() - e0[s].mean()); bsc.append(eT[s].mean() - ec[s].mean())
        # also T centred on its own mean + training D mean (level-free swap structure)
        pred_s = tj[idx] - tj[idx].mean() + Dtr[idx].mean(); es = mse(pred_s, tgt)
        bss = [es[s].mean() - ec[s].mean() for s in (rng.integers(0, len(idx), len(idx)) for _ in range(4000))]
        out['sep'][un][nm] = dict(n=int(len(idx)), mse_T=float(eT.mean()), mse_zero=float(e0.mean()), mse_trainmeanD=float(ec.mean()), mse_Tcentred_plus_Dmean=float(es.mean()),
            diff_T_minus_zero_CI=[float(np.percentile(bs0, 2.5)), float(np.percentile(bs0, 97.5))], diff_T_minus_common_CI=[float(np.percentile(bsc, 2.5)), float(np.percentile(bsc, 97.5))],
            diff_Tcentred_minus_common_CI=[float(np.percentile(bss, 2.5)), float(np.percentile(bss, 97.5))], spearman_pred_target=float(spearmanr(pred_T, tgt)[0]),
            meanT_train=float(pred_T.mean()), meanD_test=float(tgt.mean()), meanD_train=float(Dtr[idx].mean()))
    # step 5 reliability of D (all 24 swaps)
    a = D[:, HALF[0]].mean(1); b = D[:, HALF[1]].mean(1); ev = D[:, ::2].mean(1); od = D[:, 1::2].mean(1)
    out['rel'][un] = dict(timesplit_spearman=float(spearmanr(a, b)[0]), interleaved_spearman=float(spearmanr(ev, od)[0]), timesplit_pearson=float(pearsonr(a, b)[0]))
out['rel']['between_doc_spearman_D'] = float(spearmanr(Db(0).mean(1), Db(1).mean(1))[0])
out['rel']['between_doc_spearman_Tj'] = float(spearmanr(*[np.nan_to_num(jmean(Tb(w).mean(1))) for w in (0, 1)])[0])
# stop rule
for un in ('doc1', 'doc2'):
    r = out['res'][un]['all']
    out['stop'][un] = dict(bias_exceeds_2SE=bool(abs(r['bias_over_SE']) > 2), slope_exceeds_2SE=bool(r['slope_over_SE_max'] > 2))
out['stop']['bias_both'] = all(out['stop'][u]['bias_exceeds_2SE'] for u in ('doc1', 'doc2'))
out['stop']['slope_both'] = all(out['stop'][u]['slope_exceeds_2SE'] for u in ('doc1', 'doc2'))
json.dump(out, open(f'{R}/p6_results.json', 'w'), indent=1); print(json.dumps(out, indent=1))
