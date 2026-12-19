"""E-0165 p2 analysis. stage 'disc': prices on the 6 discovery traces -> pair search -> frozen pairs (sha256) ; stage 'test': untouched traces.
usage: ana165.py <repdir> <bits.npy [24x32]> <eq8.npy> <outdir> <base name> stage"""
import sys, json, hashlib, numpy as np
rep, bitsf, eqf, outd, base, stage = sys.argv[1:7]
import os; os.makedirs(outd, exist_ok=True)
NL, HD = 24, 32; DISC = list(range(6)); TEST = list(range(6, 12)); B1 = slice(0, 4); B2 = slice(4, 16)
bits = np.load(bitsf).reshape(NL, HD); EQ = np.load(eqf)                                            # [4,768,2]
Z = [np.load(f'{rep}/L{j}.npz') for j in range(NL)]
CH = np.stack([z['ch'] for z in Z]); MS = np.stack([z['mse'] for z in Z]); RS = np.stack([z['res'] for z in Z]); CW = np.stack([z['cw'] for z in Z])   # [24,N,nf,nr,2,32] ; [24,N,nf,nr,32] ; [24,N,32,2]
N = CH.shape[1]
def band(x, res, sl):
    """x [24,N,nf,nr,2,32]; res [24,N,nf,nr,32] -> mean over resolved (f, lag in band) -> [N,24,32,2], counts [N,24,32]"""
    m = res[:, :, :, sl].astype(float)[..., None, :]; num = (x[:, :, :, sl] * m).sum((2, 3)); cnt = m.sum((2, 3))             # [24,N,2,32]
    v = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
    return v.transpose(1, 0, 3, 2), cnt[:, :, 0, :].transpose(1, 0, 2)
def price(x):
    v1, c1 = band(x, RS, B1); v2, c2 = band(x, RS, B2); return 0.5 * (v1 + v2), v1, v2, c1, c2
Ch, Ch1, Ch2, n1, n2 = price(CH); Ms, Ms1, Ms2, _, _ = price(MS)
Cw = CW.transpose(1, 0, 2, 3)                                                                            # [N,24,32,2]
Eq = EQ.reshape(4, NL, HD, 2)                                                                            # [4,24,32,2]
def pairs(b):
    P = []
    for l in range(NL):
        d3 = np.where(b[l] == 3)[0]; r2 = np.where(b[l] == 2)[0]
        for d in d3:
            for r in r2: P.append((l, int(d), int(r)))
    return P
PR = pairs(bits); print('pairs', len(PR))
def delta(T, P):
    """T [..., 24,32,2] (width idx 0=2,1=3) -> cost change of the exchange donor 3->2, recipient 2->3 : [..., npairs] (negative = better)"""
    l = np.array([p[0] for p in P]); d = np.array([p[1] for p in P]); r = np.array([p[2] for p in P])
    return T[..., l, d, 0] + T[..., l, r, 1] - T[..., l, d, 1] - T[..., l, r, 0]
def mean_eligible(T, idx, minn):
    S = T[idx]; ok = np.isfinite(S).sum(0) >= minn; return np.where(ok, np.nanmean(np.where(np.isfinite(S), S, np.nan), 0), np.nan)
tcrit = {3: 2.353, 5: 2.015}
def ub(x):             # one-sided 95% bounds over axis 0 (traces): (lower, upper); df = n-1
    n = x.shape[0]; m = x.mean(0); se = x.std(0, ddof=1) / np.sqrt(n); t = tcrit[n - 1]; return m - t * se, m + t * se, m

def rank(x): return np.argsort(np.argsort(x)).astype(float)
def spear(a, b):
    ok = np.isfinite(a) & np.isfinite(b); ra, rb = rank(a[ok]), rank(b[ok]); return float(np.corrcoef(ra, rb)[0, 1])
out = dict(base=base, stage=stage, n_pairs=len(PR))
res_all = RS.astype(float); out['resolved_fraction_all'] = float(res_all.mean()); out['resolved_fraction_band1'] = float(res_all[:, :, :, B1].mean()); out['resolved_fraction_band2'] = float(res_all[:, :, :, B2].mean())
out['resolved_fraction_by_layer'] = [round(float(res_all[l].mean()), 3) for l in range(NL)]
if stage == 'disc':
    idx = DISC
    Pc = {'Ch': mean_eligible(Ch, idx, 4), 'MSE': mean_eligible(Ms, idx, 4), 'Cw': mean_eligible(Cw, idx, 4), 'Eq8': Eq.mean(0)}
    D = {k: delta(v, PR) for k, v in Pc.items()}; el = np.isfinite(D['Ch']) & np.isfinite(D['MSE'])
    out['n_eligible'] = int(el.sum())
    out['n_heads_width_eligible_ch'] = int(np.isfinite(Pc['Ch']).sum()); out['n_heads_width_total'] = int(NL * HD * 2)
    best = {}
    for k in D:
        v = np.where(el, D[k], np.inf); i = int(np.argmin(v)); best[k] = dict(pair=list(PR[i]), delta=float(D[k][i]), all_deltas={kk: float(D[kk][i]) for kk in D})
    out['best'] = best
    dtr = delta(Ch[idx], PR); lo, hi, mm = ub(dtr)
    opp = el & (D['Ch'] < 0) & (D['Eq8'] > 0) & (D['Cw'] > 0) & (D['MSE'] > 0)
    opp_res = opp & (hi < 0)
    out['n_opposing_signs_disc_mean'] = int(opp.sum()); out['n_opposing_ch_resolved_disc'] = int(opp_res.sum())
    for name, mask in (('ch_upper95_below_0', opp_res), ('signs_only', opp)):
        if mask.any():
            i = int(np.argmin(np.where(mask, D['Ch'], np.inf))); out['ch_opposing_pair'] = dict(pair=list(PR[i]), rule=name, deltas={k: float(D[k][i]) for k in D}, ch_upper95=float(hi[i])); break
    else: out['ch_opposing_pair'] = None
    out['spearman_disc'] = {k: spear(D['Ch'], D[k]) for k in ('Eq8', 'Cw', 'MSE')}
    def top(k, n):
        v = np.where(np.isfinite(D[k]), D[k], np.inf); o = np.argsort(v)[:n]; return [list(PR[i]) for i in o]
    chp = out['ch_opposing_pair']['pair'] if out['ch_opposing_pair'] else None
    menu = []
    for k in ('Eq8', 'Cw'):
        for pr_ in top(k, 12):
            if pr_ != chp and pr_ not in menu and len([m for m in menu]) < 99: menu.append(pr_)
        # exactly the top 8 of each price (menu excludes the C_h pair; a pair shared by both prices is listed once)
    m8 = []
    for k in ('Eq8', 'Cw'):
        c = 0
        for pr_ in top(k, 12):
            if pr_ == chp: continue
            if c < 8:
                c += 1
                if pr_ not in m8: m8.append(pr_)
    out['replay_menu'] = m8
    out['ch_pair_among_top8_of_a_rival'] = bool(chp is not None and any(chp in top(k, 8) for k in ('Eq8', 'Cw')))
if stage == 'test':
    fr = json.load(open(f'{outd}/frozen_{base}.json')); idx = TEST
    D = {}; Pt = {'Ch': Ch[idx], 'MSE': Ms[idx], 'Cw': Cw[idx]}
    Dt = {k: delta(v, PR) for k, v in Pt.items()}                                                    # [6, npairs]
    DEq = delta(Eq, PR)                                                                                # [4, npairs]
    out['n_untouched'] = len(idx)
    el = np.isfinite(Dt['Ch']).all(0) & np.isfinite(Dt['MSE']).all(0)
    out['n_eligible_untouched'] = int(el.sum())
    # rank correlations + trace bootstrap (resample traces; Eq. 8 fixed)
    rng = np.random.default_rng(165); B = 2000
    m_ = {k: Dt[k].mean(0) for k in Dt}; m_['Eq8'] = DEq.mean(0)
    out['spearman'] = {}
    for k in ('Eq8', 'Cw', 'MSE'):
        pt = spear(np.where(el, m_['Ch'], np.nan), np.where(el, m_[k], np.nan)); bs = []
        for _ in range(B):
            ii = rng.integers(0, len(idx), len(idx)); a_ = Dt['Ch'][ii].mean(0); b_ = (Dt[k][ii].mean(0) if k != 'Eq8' else m_['Eq8'])
            bs.append(spear(np.where(el, a_, np.nan), np.where(el, b_, np.nan)))
        out['spearman'][k] = dict(point=pt, boot95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    # pairs that oppose all three with a resolved sign: C_h gain lower bound > 0, each rival gain upper bound < 0
    gl, gu, gm = {}, {}, {}
    for k in Dt:
        lo, hi, mm = ub(-Dt[k]); gl[k], gu[k], gm[k] = lo, hi, mm
    lo, hi, mm = ub(-DEq); gl['Eq8'], gu['Eq8'], gm['Eq8'] = lo, hi, mm
    resolved_opp = el & (gl['Ch'] > 0) & (gu['Eq8'] < 0) & (gu['Cw'] < 0) & (gu['MSE'] < 0)
    signs_opp = el & (gm['Ch'] > 0) & (gm['Eq8'] < 0) & (gm['Cw'] < 0) & (gm['MSE'] < 0)
    out['n_pairs_opposing_all_three_resolved'] = int(resolved_opp.sum()); out['n_pairs_opposing_all_three_signs_only'] = int(signs_opp.sum())
    out['n_pairs_ch_gain_resolved_positive'] = int((el & (gl['Ch'] > 0)).sum())
    # the frozen C_h pair: gain under each price, pooled and per band
    pr = fr['ch_opposing_pair']
    if pr is None: out['frozen_ch_pair'] = None
    else:
        l, d, r = pr['pair']; i = PR.index((l, d, r))
        def g_(T):
            v = -delta(T, [(l, d, r)])[..., 0]; return v
        rows = {}
        for nm, T_, trs in (('Ch_pooled', Ch[idx], 5), ('Ch_band32_128', Ch1[idx], 5), ('Ch_band160_512', Ch2[idx], 5), ('MSE_pooled', Ms[idx], 5), ('MSE_band32_128', Ms1[idx], 5), ('MSE_band160_512', Ms2[idx], 5), ('Cw', Cw[idx], 5)):
            v = g_(T_); n = len(v); t = tcrit[n - 1]; m = v.mean(); se = v.std(ddof=1) / np.sqrt(n)
            rows[nm] = dict(gain_mean=float(m), lower95=float(m - t * se), upper95=float(m + t * se), per_trace=[float(x) for x in v], n=int(n), resolved_cells_mean=None)
        v = g_(Eq); n = len(v); t = tcrit[n - 1]; m = v.mean(); se = v.std(ddof=1) / np.sqrt(n)
        rows['Eq8_4tables'] = dict(gain_mean=float(m), lower95=float(m - t * se), upper95=float(m + t * se), per_trace=[float(x) for x in v], n=int(n))
        out['frozen_ch_pair'] = dict(pair=[l, d, r], gains=rows, bits_donor_recipient=[int(bits[l, d]), int(bits[l, r])])
        cnt1 = n1[idx][:, l, [d, r]]; cnt2 = n2[idx][:, l, [d, r]]; out['frozen_ch_pair']['resolved_cell_counts_per_trace_donor_recipient_band1'] = cnt1.tolist(); out['frozen_ch_pair']['resolved_cell_counts_per_trace_donor_recipient_band2'] = cnt2.tolist()
        ok_all = (rows['Ch_pooled']['lower95'] > 0) and all(rows[k]['upper95'] < 0 for k in ('MSE_pooled', 'Cw', 'Eq8_4tables'))
        out['frozen_ch_pair']['opposes_all_three_resolved_pooled'] = bool(ok_all)
        out['frozen_ch_pair']['opposes_all_three_resolved_both_bands'] = bool(ok_all and rows['Ch_band32_128']['lower95'] > 0 and rows['Ch_band160_512']['lower95'] > 0 and rows['MSE_band32_128']['upper95'] < 0 and rows['MSE_band160_512']['upper95'] < 0)
    # independent routes: best pair of each rival on the UNTOUCHED traces' own means and discovery picks
    out['rival_best_disc'] = {k: fr['best'][k]['pair'] for k in fr['best']}
s_ = json.dumps(out, indent=1, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
fn = f'{outd}/{stage}_{base}.json' if stage != 'disc' else f'{outd}/frozen_{base}.json'
open(fn, 'w').write(s_); h = hashlib.sha256(s_.encode()).hexdigest(); open(fn + '.sha256', 'w').write(h + '\n'); print(s_); print(fn, h)
