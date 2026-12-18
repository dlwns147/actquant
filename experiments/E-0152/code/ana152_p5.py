"""E-0152 p5. stage jj: block-mean J_ij (all pairs), M, JBR, JAR -> temp npz.  stage an: analysis -> results/p5_results.json. CPU numpy."""
import os; os.environ['OMP_NUM_THREADS'] = '1'
import sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ana152_p3 import L, jsdv, uniq, R
NX, NB = 24, 14
PAIRS = [(i, j) for i in range(NX) for j in range(i + 1, NX)]
TMP = sys.argv[2] if len(sys.argv) > 2 else '.'
def work(a):
    w, ch = a
    Bs = [L(f'x{n:02d}', w) for n in range(NX)]
    out = []
    for (i, j) in ch:
        out.append(jsdv(*Bs[i], *Bs[j]).reshape(NB, 1024).mean(1))
    return np.array(out)
def single(w):
    A = L('base', w); Rr = L('ref', w); Bs = [L(f'x{n:02d}', w) for n in range(NX)]
    f = lambda x: x.reshape(NB, 1024).mean(1)
    M = np.array([f(jsdv(*b, *A)) for b in Bs]); JBR = np.array([f(jsdv(*b, *Rr)) for b in Bs]); JAR = f(jsdv(*A, *Rr))
    Jii = max(float(np.abs(jsdv(*b, *b)).max()) for b in Bs)
    return M, JBR, JAR, Jii
if __name__ == '__main__' and sys.argv[1] == 'jj':
    from multiprocessing import Pool
    chunks = [PAIRS[k::4] for k in range(4)]
    with Pool(8) as p:
        res = p.map(work, [(w, c) for w in (0, 1) for c in chunks])
        sres = p.map(single, [0, 1])
    J = np.zeros((2, len(PAIRS), NB))
    for w in (0, 1):
        for k in range(4):
            idx = list(range(k, len(PAIRS), 4)); J[w, idx] = res[w * 4 + k]
    np.savez(f'{TMP}/p5_blocks.npz', J=J, M=np.array([s[0] for s in sres]), JBR=np.array([s[1] for s in sres]), JAR=np.array([s[2] for s in sres]), Jii=np.array([s[3] for s in sres]))
    print('done', J.shape)

# ---------------- analysis ----------------
def analysis():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(1525)
    z = np.load(f'{TMP}/p5_blocks.npz'); J, M, JBR, JAR, Jii = z['J'], z['M'], z['JBR'], z['JAR'], z['Jii']
    fx = json.load(open(f'{R}/forecasts.json'))['exchanges']
    heads = [{(e['up']['layer'], e['up']['head']), (e['down']['layer'], e['down']['head'])} for e in fx]
    lay = np.array([min(e['up']['layer'], e['down']['layer']) for e in fx]); step = [e['step'] for e in fx]
    P = np.array(PAIRS); I, K = P[:, 0], P[:, 1]
    prim = np.array([not (heads[i] & heads[k]) for i, k in PAIRS])
    ov = np.maximum(lay[I], lay[K])
    same_step = np.array([step[i] == step[k] for i, k in PAIRS]); same_lay = lay[I] == lay[K]
    wins = dict(all=list(range(NB)), early=[0, 1, 2, 3], late=list(range(8, 14)))
    pj = json.load(open(f'{R}/p5_predictions.json'))['pred']; p3 = json.load(open(f'{R}/p3_results.json'))['means']
    out = dict(n_pairs=len(PAIRS), n_primary=int(prim.sum()), Jii_max=[float(x) for x in Jii], gram={}, stat={}, boot={}, split={}, ref={}, stop={}, checks={})
    def core(Jb, Mb, bl):
        """Jb [pair, blocks], Mb [ex, blocks] -> per-pair J, Mi, Mj mean over blocks bl"""
        Jm = Jb[:, bl].mean(1); Mm = Mb[:, bl].mean(1); return Jm, Mm[I], Mm[K]
    for w, un in enumerate(('doc1', 'doc2')):
        # p3 M identity check + prediction file check
        for wn, bl in wins.items():
            Mm = M[w][:, bl].mean(1); out['checks'][f'{un}|{wn} max|M-p3|'] = float(np.abs(Mm - np.array(p3[f'{un}|{wn}']['M'])).max())
            d = pj[f'{un}|{wn}']; Jmax_f = np.array([d[f'{i},{k}']['J_shared'] for i, k in PAIRS])
            out['checks'][f'{un}|{wn} max|Jmax-file|'] = float(np.abs(Jmax_f - np.maximum(Mm[I], Mm[K])).max())
        # Gram PSD
        Jm, Mi, Mk = core(J[w], M[w], wins['all'])
        G = np.zeros((NX, NX)); G[np.diag_indices(NX)] = M[w].mean(1)
        gp = (Mi + Mk - Jm) / 2; G[I, K] = gp; G[K, I] = gp
        ev = np.linalg.eigvalsh(G); out['gram'][un] = dict(min_eig=float(ev.min()), max_eig=float(ev.max()), min_eig_rel=float(ev.min() / ev.max()))
        for wn, bl in wins.items():
            Jm, Mi, Mk = core(J[w], M[w], bl); G_ = (Mi + Mk - Jm) / 2; mn = np.minimum(Mi, Mk)
            Jmax, Jsum = np.maximum(Mi, Mk), Mi + Mk
            r = G_ / (mn / 2); e1 = np.abs(Jm - Jmax) / Jm; e2 = np.abs(Jm - Jsum) / Jm
            def summ(m):
                return dict(n=int(m.sum()), relerr_max_mean=float(e1[m].mean()), relerr_max_median=float(np.median(e1[m])), relerr_sum_mean=float(e2[m].mean()), relerr_sum_median=float(np.median(e2[m])),
                            r_mean=float(r[m].mean()), r_median=float(np.median(r[m])), r_sd=float(r[m].std(ddof=1)), r_q10=float(np.percentile(r[m], 10)), r_q90=float(np.percentile(r[m], 90)),
                            frac_max_closer=float((e1[m] < e2[m]).mean()), rho_r_vs_overlap=float(spearmanr(r[m], ov[m])[0]), J_over_max_mean=float((Jm / Jmax)[m].mean()))
            out['stat'][f'{un}|{wn}'] = dict(primary=summ(prim), allpairs=summ(np.ones(len(PAIRS), bool)))
            if wn == 'all':
                m = prim
                # by overlap layer tertile
                qs = np.percentile(ov[m], [33.3, 66.7]); grp = np.digitize(ov, qs)
                out['stat'][f'{un}|{wn}']['r_by_overlap_tertile'] = {str(g): dict(n=int((m & (grp == g)).sum()), ov_range=[int(ov[m & (grp == g)].min()), int(ov[m & (grp == g)].max())], r_mean=float(r[m & (grp == g)].mean())) for g in range(3)}
                for nm, mk in (('same_step', same_step), ('diff_step', ~same_step), ('same_earliest_layer', same_lay), ('diff_earliest_layer', ~same_lay)):
                    mm = m & mk
                    out['split'][f'{un}|{nm}'] = dict(n=int(mm.sum()), r_mean=float(r[mm].mean()) if mm.sum() else None, frac_max_closer=float((e1[mm] < e2[mm]).mean()) if mm.sum() else None, relerr_max_mean=float(e1[mm].mean()) if mm.sum() else None, relerr_sum_mean=float(e2[mm].mean()) if mm.sum() else None)
            # stop rule: gap = min(Mi,Mj) vs its paired block SE
            if wn == 'all':
                gapb = np.minimum(M[w][I][:, bl], M[w][K][:, bl]); se = gapb.std(1, ddof=1) / np.sqrt(len(bl)); ratio = gapb.mean(1) / se
                out['stop'][un] = dict(median_gap_over_SE=float(np.median(ratio[prim])), min=float(ratio[prim].min()))
                # SE of (J-Jmax)-(J-Jsum) abs-error difference per block
                Jb = J[w][:, bl]; Mb = M[w][:, bl]; dd = np.abs(Jb - (Mb[I] + Mb[K])) - np.abs(Jb - np.maximum(Mb[I], Mb[K]))
                out['stop'][un]['median_errdiff_over_SE'] = float(np.median((dd.mean(1) / (dd.std(1, ddof=1) / np.sqrt(len(bl))))[prim]))
        # bootstrap: swaps and blocks (window all) on mean r over primary pairs and on frac max closer
        def mr(Jb, Mb, bl, wt=None):
            Jm, Mi, Mk = core(Jb, Mb, bl); r = ((Mi + Mk - Jm) / 2) / (np.minimum(Mi, Mk) / 2)
            e1 = np.abs(Jm - np.maximum(Mi, Mk)) / Jm; e2 = np.abs(Jm - Mi - Mk) / Jm
            wt = prim.astype(float) if wt is None else wt * prim
            return (wt * r).sum() / wt.sum(), (wt * (e1 < e2)).sum() / wt.sum()
        for wn in ('all', 'early', 'late'):
            bl = np.array(wins[wn]); bs_s = []; bs_b = []
            for _ in range(2000):
                c = np.bincount(rng.integers(0, NX, NX), minlength=NX).astype(float); wt = c[I] * c[K]   # distinct swaps only; duplicates of same swap give no pair
                if (wt * prim).sum() > 0: bs_s.append(mr(J[w], M[w], bl, wt))
                bs_b.append(mr(J[w], M[w], rng.choice(bl, len(bl))))
            f = lambda a, q: [float(np.percentile(np.array(a)[:, q], 2.5)), float(np.percentile(np.array(a)[:, q], 97.5))]
            out['boot'][f'{un}|{wn}'] = dict(r_mean_swap_CI=f(bs_s, 0), r_mean_block_CI=f(bs_b, 0), fracmax_swap_CI=f(bs_s, 1), fracmax_block_CI=f(bs_b, 1))
        # reference side
        D = JBR[w] - JAR[w][None]; Pq = D - M[w]
        for wn, bl in wins.items():
            Dm = D[:, bl].mean(1); se = D[:, bl].std(1, ddof=1) / np.sqrt(len(bl)); Mm = M[w][:, bl].mean(1); Jar = JAR[w][bl].mean()
            cosx = (Pq[:, bl].mean(1) / 2) / np.sqrt(Mm * Jar)
            out['ref'][f'{un}|{wn}'] = dict(D_mean=float(Dm.mean()), D_se_of_mean=float(np.sqrt((se ** 2).sum()) / NX), sd_D_over_swaps=float(Dm.std(ddof=1)), sd_from_block_SE_alone=float(np.sqrt((se ** 2).mean())),
                                          cos_mean=float(cosx.mean()), cos_min=float(cosx.min()), cos_max=float(cosx.max()), JAR=float(Jar), M_mean=float(Mm.mean()), P_mean=float(Pq[:, bl].mean()))
        # mean D bootstrapped over blocks of the swap-mean
        bl = np.array(wins['all']); Dsw = D[:, bl].mean(0); out['ref'][f'{un}|all']['D_swapmean_block_SE'] = float(Dsw.std(ddof=1) / np.sqrt(len(bl)))
    json.dump(out, open(f'{R}/p5_results.json', 'w'), indent=1); print(json.dumps(out, indent=1))
if __name__ == '__main__' and sys.argv[1] == 'an': analysis()
