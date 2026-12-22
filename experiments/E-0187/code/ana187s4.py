"""E-0187 step 4 analysis (closing-mechanism test; frozen in step4.md before any output). numpy only.
Input: br187s4 outputs DIR/s4[ab]_NN.jsonl + .npz (columns: 0 lp_forced 1 lp_think_end 2 lp_im_end 3 entropy 4 kl(EX||row) 5 phase 6 argmax 7 lp_argmax
8 sample==forced). Array index i = decode step i + 1, predicting text[i + 1]; the close index c (first </think> of the text; for a closed text
without one, its final <|im_end|>) is predicted at index c - 1.
Statistics (pair bootstrap: 10,000 resamples, numpy default_rng(0) per interval; mean of per-pair values):
  PRIMARY  D_close(P)   = lpTE_Q9(c) - lpTE_HX(c) on the Q9-only-cap pairs, HX text (set P, c = HX's own close: </think> pairs only)
           dKL(P)       = mean_i KL(EX||Q9) - mean_i KL(EX||HX) over all steps of the same pairs
  SELECTION CONTROL (set B, both-closed pairs, both texts): on its own text the generating arm's close is selected upward (it sampled </think> there),
           so D_close(Bh) = true - s_HX, D_close(Bq) = true + s_Q9.  s_hat = (D_close(Bq) - D_close(Bh)) / 2, true_B = (D_close(Bh) + D_close(Bq)) / 2
           (per pair, then averaged).  D_close_corr(P) = D_close(P) + s_hat (P and B resampled independently).
  unselected comparators at c: D_QE = lpTE_Q9(c) - lpTE_EX(c), D_HE = lpTE_HX(c) - lpTE_EX(c)
  VERDICT (frozen): LOCAL       iff CI_hi(D_close(P)) < 0 and CI_hi(D_close_corr(P)) < 0
                    SELECTION   iff CI_hi(D_close(P)) < 0 and CI_hi(D_close_corr(P)) >= 0
                    NO_DEFICIT  iff CI_hi(D_close(P)) >= 0
                    KL_BLIND    iff LOCAL and CI_hi(dKL(P)) < 0  (Q9 closer to EX on average, yet lower closing probability)
  SECONDARY: candidate positions (i < c - 1 with p_EX(</think>) >= THR, THR = 0.01; the text did not close there): per pair mean of
           lpTE_Q9 - lpTE_HX (D_cand) and of lpTE_Q9 - lpTE_EX; integrated hazard log sum_i<c-1 p_Q9(TE) - log sum p_HX(TE) (logHR);
           D_cand_corr = D_cand - u_hat (u_hat = (D_cand(Bh) - D_cand(Bq)) / 2: the generator's weak downward selection at its non-close candidates);
           closing-window KL (i in [c - 65, c - 2]); answer end D_end = lp_Q9 - lp_HX of the final token; answer-token mean lp (c .. n - 2).
  PHASE: on P candidate positions, per phase 0..8 (Q9 row's phase before the write), pair-clustered mean of lpTE_Q9 - lpTE_HX and of
           KL_Q9 - KL_HX (all steps); contrast phase 0 minus phases 1-8 (pair bootstrap); D_close by the phase at c (descriptive, n per phase).
  INTERVENTIONS (P): Delta_X = D_close(Q9X) - D_close(Q9) for X = x2 (2-bit heads := EX), xH (wider heads := EX), fc (forced commit at c - 1);
           same for dKL, D_cand and D_region (mean lp of the forced tokens text[c .. c + 8]: the close and the first answer tokens).
           Attribution rule (frozen; on D_cand, ~tens of candidate positions per pair, because one close point per pair is too noisy for a
           difference of two arms (synthetic test: Delta_x2 at c alone missed a +0.25 effect)): 2BIT iff CI_lo(Delta_x2 D_cand) > 0 and
           CI(Delta_xH D_cand) contains 0; WIDE iff the reverse; BOTH iff both CI_lo > 0; NEITHER otherwise.
           PHASE_CAUSAL (fc acts only from the close read on, so on D_close): CI(Delta_fc D_close) excludes 0 (sign reported); D_region beside it.
  MIRROR (set M, HX-only-cap pairs, Q9 text): D_close(M) = lpTE_Q9(c) - lpTE_HX(c) (selection predicts > 0).
  OWN TEXT (set O, Q9's capped text of the P pairs): per pair EX hazard sum_i p_EX(TE), logHR Q9 vs EX and HX vs EX, count of positions with
           p_EX(TE) >= 0.1 / 0.01 (missed closes), D at those positions (Q9 - EX, HX - EX); EX hazard on O texts vs on P texts of the same items
           (log ratio; < 0 = the Q9 text is less closable even for the exact model: trajectory account).
  FIDELITY: per set and arm, median first_div and share of sample==forced over the first 256 steps (HX row on HX text = the deployed sampler path).
usage: ana187s4.py OUT_DIR results/step4.json [--glob 's4[ab]_[0-9][0-9].jsonl']   (tier a alone is accepted: M / O report n/a)"""
import sys, os, json, glob, argparse
import numpy as np

NB = 10000; THR = 0.01; WIN = 64
LP, TEc, IMc, ENT, KL, PH, AMX, LPA, SEQ = range(9)


def load(d, pat):
    G = {}
    for f in sorted(glob.glob(os.path.join(d, pat))):
        z = np.load(f + '.npz')
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l); m = r['meta']
            G.setdefault(r['group'], dict(meta=m, arms={}, info={}))
            g = G[r['group']]; a = m['arm']
            assert a not in g['arms'], ('duplicate arm', r['group'], a)
            assert r['complete'], ('incomplete row', r['rid'])
            g['arms'][a] = z[r['rid']].astype(np.float64); g['info'][a] = dict(first_div=r['first_div'], steps=r['steps'])
    for k, g in G.items():
        ns = {a: x.shape[0] for a, x in g['arms'].items()}
        assert len(set(ns.values())) == 1, ('arm lengths differ', k, ns)
        assert 'EX' in g['arms'] and 'HX' in g['arms'] and 'Q9' in g['arms'], ('group lacks EX/HX/Q9', k)
    return G


def boot(x, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    if x.size == 0: return dict(m=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed); idx = rng.integers(0, x.size, size=(NB, x.size))
    bm = x[idx].mean(1)
    return dict(m=float(x.mean()), lo=float(np.quantile(bm, 0.025)), hi=float(np.quantile(bm, 0.975)), n=int(x.size))


def boot2(x, y, f, seed=0):
    """CI of f(mean x, mean y), x and y resampled independently"""
    x = np.asarray(x, float); y = np.asarray(y, float); rng = np.random.default_rng(seed)
    bx = x[rng.integers(0, x.size, size=(NB, x.size))].mean(1); by = y[rng.integers(0, y.size, size=(NB, y.size))].mean(1)
    v = f(bx, by)
    return dict(m=float(f(x.mean(), y.mean())), lo=float(np.quantile(v, 0.025)), hi=float(np.quantile(v, 0.975)), nx=int(x.size), ny=int(y.size))


def lse(v): v = np.asarray(v, float); mx = v.max(); return float(mx + np.log(np.exp(v - mx).sum()))


def per_group(g):
    m = g['meta']; A = g['arms']; c = m['c']; n = A['EX'].shape[0] + 1; out = dict(set=m['set'], pair=m['pair'], text=m['text'], task=m['task'], c=c,
                                                                                        c_is_te=m['c_is_te'], n=n)
    ex = A['EX']
    if c is not None:
        assert 1 <= c <= n - 1
        if m['c_is_te']: assert np.allclose(ex[c - 1, LP], ex[c - 1, TEc]), ('forced token at c is not </think>', m['pair'])
        i = c - 1; cand = np.nonzero(np.exp(ex[:max(i, 0), TEc]) >= THR)[0]; w0 = max(0, i - WIN)
        out['p_ex_c'] = float(np.exp(ex[i, TEc])); out['n_cand'] = int(cand.size); out['phase_c'] = int(A['Q9'][i, PH])
        for a, x in A.items():
            out[f'lpTE_c_{a}'] = float(x[i, TEc]); out[f'lp_end_{a}'] = float(x[-1, LP])
            out[f'lp_reg_{a}'] = float(x[i:i + 9, LP].mean())
            out[f'lp_ans_{a}'] = float(x[c:, LP].mean()) if n - 1 > c else None      # answer tokens text[c + 1 ..]
            out[f'haz_{a}'] = lse(x[:i, TEc]) if i > 0 else None
            out[f'cand_{a}'] = x[cand, TEc] if cand.size else None
            if a != 'EX': out[f'kl_all_{a}'] = float(x[:, KL].mean()); out[f'kl_win_{a}'] = float(x[w0:i, KL].mean()) if i > w0 else None
    else:                                   # capped text (set O): whole-text hazard and missed closes
        for a, x in A.items():
            out[f'haz_{a}'] = lse(x[:, TEc])
            if a != 'EX': out[f'kl_all_{a}'] = float(x[:, KL].mean())
        for thr in (0.1, 0.01):
            pos = np.nonzero(np.exp(ex[:, TEc]) >= thr)[0]; out[f'n_miss_{thr}'] = int(pos.size)
            for a in ('HX', 'Q9'): out[f'dmiss_{thr}_{a}'] = float((A[a][pos, TEc] - ex[pos, TEc]).mean()) if pos.size else None
    out['_A'] = A; out['_cand_idx'] = cand if c is not None else None
    return out


def dcl(rows, a, b='HX'):
    return [r[f'lpTE_c_{a}'] - r[f'lpTE_c_{b}'] for r in rows if r.get(f'lpTE_c_{a}') is not None and r.get(f'lpTE_c_{b}') is not None]


def dcand(rows, a, b='HX'):
    return [float((r[f'cand_{a}'] - r[f'cand_{b}']).mean()) for r in rows if r.get(f'cand_{a}') is not None]


def dkl(rows, a, b='HX', key='kl_all'):
    return [r[f'{key}_{a}'] - r[f'{key}_{b}'] for r in rows if r.get(f'{key}_{a}') is not None and r.get(f'{key}_{b}') is not None]


def phase_split(rows):
    """pair-clustered per-phase means of lpTE_Q9 - lpTE_HX on candidate positions and of KL_Q9 - KL_HX on all steps"""
    out = dict(cand={}, kl={}); per_pair = []
    for r in rows:
        A = r['_A']; ph = A['Q9'][:, PH].astype(int); d_kl = A['Q9'][:, KL] - A['HX'][:, KL]
        ci = r['_cand_idx']; rec = dict(kl={p: d_kl[ph == p].mean() for p in range(9) if (ph == p).any()}, cand={})
        if ci is not None and ci.size:
            dd = A['Q9'][ci, TEc] - A['HX'][ci, TEc]; pp = ph[ci]
            rec['cand'] = {p: dd[pp == p].mean() for p in range(9) if (pp == p).any()}
            if (pp == 0).any() and (pp > 0).any(): rec['c0'] = dd[pp == 0].mean() - dd[pp > 0].mean()
        rec['k0'] = d_kl[ph == 0].mean() - d_kl[ph > 0].mean()
        per_pair.append(rec)
    for p in range(9):
        out['cand'][p] = boot([q['cand'][p] for q in per_pair if p in q['cand']]); out['kl'][p] = boot([q['kl'][p] for q in per_pair if p in q['kl']])
    out['cand_phase0_minus_rest'] = boot([q['c0'] for q in per_pair if 'c0' in q])
    out['kl_phase0_minus_rest'] = boot([q['k0'] for q in per_pair])
    by = {}
    for r in rows:
        if r.get('lpTE_c_Q9') is not None: by.setdefault(r['phase_c'], []).append(r['lpTE_c_Q9'] - r['lpTE_c_HX'])
    out['d_close_by_phase_at_c'] = {p: dict(n=len(v), m=float(np.mean(v))) for p, v in sorted(by.items())}
    return out


def fidelity(rows):
    out = {}
    for r in rows:
        for a, x in r['_A'].items():
            k = f"{r['set']}{r['text'][0].lower()}_{a}"; out.setdefault(k, dict(eq256=[], n=0))
            out[k]['eq256'].append(float(x[:256, SEQ].mean())); out[k]['n'] += 1
    return {k: dict(n=v['n'], eq256_median=float(np.median(v['eq256']))) for k, v in sorted(out.items())}


def verdicts(R):
    P, corr, kl = R['primary']['d_close'], R['primary']['d_close_corr'], R['primary']['dkl']
    if P['hi'] is None: v = 'NO_DATA'
    elif P['hi'] >= 0: v = 'NO_DEFICIT'
    elif corr['hi'] < 0: v = 'LOCAL'
    else: v = 'SELECTION'
    out = dict(closing=v, kl_blind=bool(v == 'LOCAL' and kl['hi'] is not None and kl['hi'] < 0))
    I = R.get('interventions', {})
    if I:
        x2, xh, fc = I['x2']['d_cand'], I['xH']['d_cand'], I['fc']['d_close']
        pos = lambda z: z['lo'] is not None and z['lo'] > 0
        zero = lambda z: z['lo'] is not None and z['lo'] <= 0 <= z['hi']
        out['attribution'] = ('BOTH' if pos(x2) and pos(xh) else '2BIT' if pos(x2) and zero(xh) else 'WIDE' if pos(xh) and zero(x2) else 'NEITHER')
        out['phase_causal'] = (None if fc['lo'] is None else 'NO' if fc['lo'] <= 0 <= fc['hi'] else ('FC_HELPS' if fc['lo'] > 0 else 'FC_HURTS'))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('outdir'); ap.add_argument('res'); ap.add_argument('--glob', default='s4[ab]_[0-9][0-9].jsonl')
    a = ap.parse_args()
    G = load(a.outdir, a.glob); rows = [per_group(g) for g in G.values()]
    S = {}
    for r in rows: S.setdefault((r['set'], r['text']), []).append(r)
    P = [r for r in S.get(('P', 'HX'), []) if r['c_is_te']]
    Bh = {r['pair']: r for r in S.get(('B', 'HX'), [])}; Bq = {r['pair']: r for r in S.get(('B', 'Q9'), [])}
    bp = sorted(set(Bh) & set(Bq))
    s_pp = [((Bq[p]['lpTE_c_Q9'] - Bq[p]['lpTE_c_HX']) - (Bh[p]['lpTE_c_Q9'] - Bh[p]['lpTE_c_HX'])) / 2 for p in bp]
    t_pp = [((Bq[p]['lpTE_c_Q9'] - Bq[p]['lpTE_c_HX']) + (Bh[p]['lpTE_c_Q9'] - Bh[p]['lpTE_c_HX'])) / 2 for p in bp]
    R = dict(n=dict(P=len(P), P_all=len(S.get(('P', 'HX'), [])), B_pairs=len(bp), M=len(S.get(('M', 'Q9'), [])), O=len(S.get(('O', 'Q9'), []))), thr=THR)
    dP = dcl(P, 'Q9')
    R['primary'] = dict(d_close=boot(dP), dkl=boot(dkl(P, 'Q9')),
                        d_close_corr=boot2(dP, s_pp, lambda x, y: x + y) if dP and s_pp else dict(m=None, lo=None, hi=None),
                        d_QE=boot(dcl(P, 'Q9', 'EX')), d_HE=boot(dcl(P, 'HX', 'EX')),
                        p_ex_at_c_median=float(np.median([r['p_ex_c'] for r in P])) if P else None)
    R['selection_control'] = dict(s_hat=boot(s_pp), true_B=boot(t_pp), d_close_Bh=boot(dcl(list(Bh.values()), 'Q9')), d_close_Bq=boot(dcl(list(Bq.values()), 'Q9')),
                                  dkl_Bh=boot(dkl(list(Bh.values()), 'Q9')), dkl_Bq=boot(dkl(list(Bq.values()), 'Q9')))
    R['secondary'] = dict(d_cand=boot(dcand(P, 'Q9')), d_cand_QE=boot(dcand(P, 'Q9', 'EX')), d_cand_HE=boot(dcand(P, 'HX', 'EX')),
                          logHR_Q9_HX=boot([r['haz_Q9'] - r['haz_HX'] for r in P if r.get('haz_Q9') is not None]),
                          dkl_window=boot(dkl(P, 'Q9', key='kl_win')), d_end=boot([r['lp_end_Q9'] - r['lp_end_HX'] for r in S.get(('P', 'HX'), [])]),
                          d_region=boot([r['lp_reg_Q9'] - r['lp_reg_HX'] for r in P]),
                          d_answer_lp=boot([r['lp_ans_Q9'] - r['lp_ans_HX'] for r in P if r.get('lp_ans_Q9') is not None]),
                          n_cand_median=float(np.median([r['n_cand'] for r in P])) if P else None)
    # candidate positions lie BEFORE the generator's close: there the generating arm sampled a non-</think> token (downward selection, weak at small p);
    # u_hat = (D_cand(Bh) - D_cand(Bq)) / 2 per B pair, D_cand_corr(P) = D_cand(P) - u_hat
    u_pp = [(float((Bh[p]['cand_Q9'] - Bh[p]['cand_HX']).mean()) - float((Bq[p]['cand_Q9'] - Bq[p]['cand_HX']).mean())) / 2
            for p in bp if Bh[p].get('cand_Q9') is not None and Bq[p].get('cand_Q9') is not None]
    dc = dcand(P, 'Q9')
    R['secondary']['u_hat_cand'] = boot(u_pp)
    R['secondary']['d_cand_corr'] = boot2(dc, u_pp, lambda x, y: x - y) if dc and u_pp else dict(m=None, lo=None, hi=None)
    R['phase'] = phase_split(P) if P else None
    if P and all(k in P[0]['_A'] for k in ('Q9x2', 'Q9xH', 'Q9fc')):
        I = {}
        for x in ('x2', 'xH', 'fc'):
            arm = 'Q9' + x
            I[x] = dict(d_close=boot([u - v for u, v in zip(dcl(P, arm), dP)]), d_close_vs_HX=boot(dcl(P, arm)),
                        dkl=boot([u - v for u, v in zip(dkl(P, arm), dkl(P, 'Q9'))]), d_cand=boot([u - v for u, v in zip(dcand(P, arm), dcand(P, 'Q9'))]),
                        d_region=boot([r[f'lp_reg_{arm}'] - r['lp_reg_Q9'] for r in P]))
        R['interventions'] = I
    M = S.get(('M', 'Q9'), [])
    R['mirror'] = dict(d_close=boot(dcl([r for r in M if r['c_is_te']], 'Q9')), dkl=boot(dkl(M, 'Q9')))
    O = S.get(('O', 'Q9'), []); Ph = {r['pair']: r for r in S.get(('P', 'HX'), [])}
    Ocap = [r for r in O if r['c'] is None]
    R['own_text'] = dict(n_capped_no_close=len(Ocap), logHR_Q9_EX=boot([r['haz_Q9'] - r['haz_EX'] for r in Ocap]),
                         logHR_HX_EX=boot([r['haz_HX'] - r['haz_EX'] for r in Ocap]),
                         n_miss_0p1_median=float(np.median([r['n_miss_0.1'] for r in Ocap])) if Ocap else None,
                         n_miss_0p01_median=float(np.median([r['n_miss_0.01'] for r in Ocap])) if Ocap else None,
                         dmiss_0p01_Q9=boot([r['dmiss_0.01_Q9'] for r in Ocap]), dmiss_0p01_HX=boot([r['dmiss_0.01_HX'] for r in Ocap]),
                         ex_hazard_O_minus_P=boot([r['haz_EX'] - Ph[r['pair']]['haz_EX'] for r in Ocap if r['pair'] in Ph and Ph[r['pair']].get('haz_EX') is not None]),
                         dkl=boot(dkl(O, 'Q9')))
    R['fidelity'] = fidelity(rows)
    R['verdict'] = verdicts(R)
    R['per_pair_P'] = [{k: v for k, v in r.items() if not k.startswith('_') and not k.startswith('cand_')} for r in S.get(('P', 'HX'), [])]
    json.dump(R, open(a.res, 'w'), indent=1, default=float)
    show = lambda z: f"{z['m']:+.3f} [{z['lo']:+.3f}, {z['hi']:+.3f}]" if z.get('m') is not None and z.get('lo') is not None else 'n/a'
    print('n', R['n'])
    print('PRIMARY D_close(P) Q9-HX', show(R['primary']['d_close']), '| corrected', show(R['primary']['d_close_corr']), '| dKL', show(R['primary']['dkl']))
    print('  Q9-EX at c', show(R['primary']['d_QE']), '| HX-EX at c', show(R['primary']['d_HE']), '| s_hat', show(R['selection_control']['s_hat']),
          '| true_B', show(R['selection_control']['true_B']))
    print('SECONDARY D_cand', show(R['secondary']['d_cand']), '| corrected', show(R['secondary']['d_cand_corr']), '| logHR', show(R['secondary']['logHR_Q9_HX']), '| D_end', show(R['secondary']['d_end']))
    if R.get('interventions'):
        for x, v in R['interventions'].items():
            print(f'  Delta_{x} close', show(v['d_close']), '| cand', show(v['d_cand']), '| region', show(v['d_region']), '| vs HX', show(v['d_close_vs_HX']), '| dKL', show(v['dkl']))
    if R['phase']: print('PHASE cand phase0-rest', show(R['phase']['cand_phase0_minus_rest']), '| KL phase0-rest', show(R['phase']['kl_phase0_minus_rest']))
    print('MIRROR', show(R['mirror']['d_close']), '| OWN logHR Q9-EX', show(R['own_text']['logHR_Q9_EX']), 'HX-EX', show(R['own_text']['logHR_HX_EX']),
          '| EX hazard O-P', show(R['own_text']['ex_hazard_O_minus_P']))
    print('VERDICT', R['verdict'])


if __name__ == '__main__': main()
