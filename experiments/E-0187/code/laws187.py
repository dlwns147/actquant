"""E-0187 step 3 frozen-forecast comparison of four width x layout laws on HELD-OUT histories (frozen in step3.md before any replay output).
Tables (replay187 outputs, all 768 heads): calibration set CAL (24 histories) -> every law's inputs; held-out set HO (24 other histories) -> the
truth. Per head, layout L, width w, pooled over a set's histories: D[h, L, w] = sum rerr / sum nst (read error per write);
eps[h, L, w] = sum e2c / sum nc (energy injected per encode); sp2 (mean squared grid spacing per element per encode); per head a_bar = mean decay,
wr = mean exact write energy ||beta k delta^T||^2 per step.
Common information set (every law, CAL only): the read error at the head's OWN width w0 in each layout, the injection energies eps at every cell
(an encode-side quantity, like PACE's e_h, measured per width), decay and write statistics. No law sees CAL read errors at w != w0.
Laws (forecast F[h, L, w]):
  POW4  4^-b (E-0185 21:58 assumption): F = D[L, w0] * 4^(w0 - w)
  PACE  arXiv 2610.29545 Eq. 5, E_h = e_h / (1 - a_h^(2 dP)), e_h = energy one rounding adds (measured per width: eps[Q1, w]); dP = the commit period;
        anchored once per head at (w0, Q1): F[Qp|Qpx, w] = D[Q1, w0] * (eps[Q1, w] / eps[Q1, w0]) * (1 - a^2) / (1 - a^(2p)); F[HX, w] =
        D[HX, w0] * eps[Q1, w] / eps[Q1, w0] (PACE has no queue term)
  DECO  commit-error decomposition D(w, p) = (1/p) G_h eps_commit(w, p) + D_pending(p) + C, G_h = D[Q1, w0] / eps[Q1, w0] (anchor (w0, Q1)),
        eps_commit = the measured per-commit energy at (w, p) (exact-pending variant Qpx: pure commit term), D_pending(p) = max(D[Qp, w0] - D[Qpx, w0], 0)
        (fp8 pending storage, width-free), C = 0: F[Qpx, w] = G_h eps[Qpx, w] / p; F[Qp, w] = F[Qpx, w] + D_pending(p); F[HX, w] = D[HX, w0] *
        eps[HX, w] / eps[HX, w0]
  SWMP  two-regime swamping: ratio D(w, p) / D(w, 1) = 1/p + (1 - 1/p) / (1 + rho^2), rho_h(w) = rms write element / rms grid spacing at w =
        sqrt(wr / (K V sp2[Q1, w])) (-> 1/p for writes >> step, -> 1 for writes << step); D(w, 1) = D[Q1, w0] * eps[Q1, w] / eps[Q1, w0]; HX as PACE
  references (not contestants): SEP = no interaction, F[L, w] = D[L, w0] * eps[HX, w] / eps[HX, w0];  EMP = the full CAL table D[L, w] (ceiling)
Exchange score (DIAGNOSTIC since review v4; was primary): sign of byte-balanced exchanges between heads under the Q9 layout, from the incumbent (HX1017 widths): head h up one menu
step, head g down one step with EXACTLY equal step bytes (2<->3: 1,280 B; 3<->4: 2,048 B; 4<->6, 6<->8: 4,096 B; per value head; Q9 pending bytes
unchanged). Value in the allocator's currency J_h(w) = omega_h D[h, Q9, w], omega_h = c69_h(w0) / D_CAL[h, HX, w0] (the incumbent's p69 single-head
JSD cost per unit of its own deployed read error; the cross-head weight is held fixed so the laws differ only in the width x layout response).
dJ = J_h(up) - J_h(w0) + J_g(down) - J_g(w0); truth = HO table. Score = |dJ_true|-weighted share of exchanges whose predicted sign is right
(sign accuracy plain also reported). The share is taken on the CONTESTED exchanges, |dJ_true| <= its median over all exchanges (HO truth,
identical set for every law): all-pairs exchanges are dominated by between-head omega*D gaps that every law gets right from the shared own-width
anchor (synthetic test: POW4 0.985 vs 1.0 all-pairs even with a 0.7-sigma per-(head,width) departure from 4^-w); the all-pairs share is reported
as weighted_all. A winner margin < 0.01 is reported as a tie (no law selected by this score). Exchange winner = highest exchange score among POW4 / PACE / DECO / SWMP (diagnostic); history bootstrap over HO (200) gives each
law's share of resamples where it is best. Secondary: the same under HX (per-write) and Q3 / Q5; the within-head interaction itself (is
D[Q9, w] / D[HX, w] width-dependent WITHIN heads on HO: median over heads of the 8-bit / 2-bit ratio-of-ratios, from the full HO table).
PRIMARY (review v4 (3), frozen): allocation-level held-out test. Competitors P69 (c69 itself), POW4, PACE, DECO, SWMP, SEP, EMP; each gives ONE
plan from CAL by the same exact-byte DP (alloc187.dp, 6,997,856 B; cost = omega_h F[h, Q9, w], iso; P69: c69). Score on HO:
J_HO(b) = sum_h omega_h D_HO[h, Q9, b_h]; improvement over HX1017 = J_HO(HX1017) - J_HO(b); regret = J_HO(b) - J_HO(b*), b* = DP on the HO table;
paired HO-history bootstrap (--nboot-alloc 200, seed 1; b* re-solved per resample). Winner = lowest J_HO; 'separated' iff the winner-minus-runner-up
improvement CI excludes 0; HXQ is built (alloc187 LAW = winner) only if the winner's improvement CI lower bound > 0.
usage: laws187.py REPLAY_DIR MANIFEST(rec_manifest.json) COSTS69(costs69.npz) out.json [--forecast-dir DIR]  (writes DIR/F_<law>.npy for alloc187)"""
import sys, glob, os, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alloc187 as A                                          # the exact-byte DP shared by every competitor
K = V = 128; MENU = [2, 3, 4, 6, 8]; TRANS = 16          # = replay187.TRANS
D_ = 128

def _jd(o):
    import numpy as _n
    if isinstance(o, _n.generic): return o.item()
    if isinstance(o, _n.ndarray): return o.tolist()
    raise TypeError(type(o))

def hb(b): return b * D_ * D_ // 8 + 2 * D_ + (2 * D_ * D_ // 32 if b == 2 else 2 * D_)
LAWS = ['POW4', 'PACE', 'DECO', 'SWMP']; REFS = ['SEP', 'EMP']


def load(RD, hids):
    acc = None; files = []
    for g in hids:
        f = f'{RD}/{g}.npz'; assert os.path.exists(f), ('missing replay output', f); z = np.load(f); files.append(f)
        if acc is None:
            acc = {k: np.zeros_like(z[k], dtype=np.float64) for k in ('rerr', 'e2c', 'nc', 'sp2', 'wr2', 'a1', 'a2', 'nst', 'rerr_late')}; acc['nl'] = np.zeros_like(acc['nst']); meta = dict(L=list(z['layouts']), W=list(z['widths']), w0=z['w0'])
        for k in acc:
            if k == 'nl': acc[k] += np.maximum(z['nst'] - TRANS, 0)
            else: acc[k] += z[k]
    return acc, meta, files


def tables(acc):
    nst = acc['nst'][:, None, None]
    return dict(D=acc['rerr'] / np.maximum(nst, 1), D_late=acc['rerr_late'] / np.maximum(acc['nl'][:, None, None], 1), eps=acc['e2c'] / np.maximum(acc['nc'], 1), sp2=acc['sp2'] / np.maximum(acc['nc'], 1),
                a=acc['a1'] / np.maximum(acc['nst'], 1), wr=acc['wr2'] / np.maximum(acc['nst'], 1))


def forecasts(T, meta):
    L, W, w0 = meta['L'], meta['W'], meta['w0']; nh = len(w0); i0 = np.array([W.index(int(b)) for b in w0]); ar = np.arange(nh)
    D, eps, sp2, a, wr = T['D'], T['eps'], T['sp2'], T['a'], T['wr']; Wv = np.array(W, float)
    own = lambda X, l: X[ar, L.index(l), i0][:, None]                 # [nh, 1]
    rel = lambda l: eps[:, L.index(l), :] / np.maximum(own(eps, l), 1e-30)
    F = {n: np.full(D.shape, np.nan) for n in LAWS + REFS}
    for l in L:
        li = L.index(l); p = 1 if l == 'HX' else int(l[1]); ex = l.endswith('x')
        F['POW4'][:, li] = own(D, l) * 4.0 ** (w0[:, None] - Wv[None])
        F['SEP'][:, li] = own(D, l) * rel('HX'); F['EMP'][:, li] = D[:, li]
        if l == 'HX':
            for n in ('PACE', 'SWMP'): F[n][:, li] = own(D, 'HX') * rel('Q1')
            F['DECO'][:, li] = own(D, 'HX') * rel('HX'); continue
        base = own(D, 'Q1') * rel('Q1')
        F['PACE'][:, li] = base * ((1 - a ** 2) / np.maximum(1 - a ** (2 * p), 1e-30))[:, None]
        rho2 = wr[:, None] / np.maximum(K * V * sp2[:, L.index('Q1'), :], 1e-30)
        F['SWMP'][:, li] = base * (1.0 / p + (1 - 1.0 / p) / (1 + rho2))
        G = own(D, 'Q1') / np.maximum(own(eps, 'Q1'), 1e-30)
        if p == 1: F['DECO'][:, li] = G * eps[:, li]
        else:
            lx = L.index(f'Q{p}x'); commit = G * eps[:, lx] / p
            pend = 0.0 if ex else np.maximum(own(D, f'Q{p}') - own(D, f'Q{p}x'), 0)
            F['DECO'][:, li] = commit + pend
    return F


def exchanges(w0):
    """balanced (h up, g down) pairs from the incumbent: arrays (h, iu, g, id) of head ids and target width indexes"""
    i0 = np.array([MENU.index(int(b)) for b in w0]); n = len(w0); out = []
    up = {i: hb(MENU[i + 1]) - hb(MENU[i]) for i in range(4)}; dn = {i: hb(MENU[i]) - hb(MENU[i - 1]) for i in range(1, 5)}
    for iu, bu in up.items():
        for idn, bd in dn.items():
            if bu != bd: continue
            H = np.nonzero(i0 == iu)[0]; G = np.nonzero(i0 == idn)[0]
            hh, gg = np.meshgrid(H, G, indexing='ij'); m = hh != gg
            out.append(np.stack([hh[m], np.full(m.sum(), iu + 1), gg[m], np.full(m.sum(), idn - 1)], 1))
    return np.concatenate(out)


def dJ(X, li, om, ex, i0):
    h, iu, g, idn = ex.T
    return om[h] * (X[h, li, iu] - X[h, li, i0[h]]) + om[g] * (X[g, li, idn] - X[g, li, i0[g]])


def score(F, Dh, li, om, ex, i0):
    t = dJ(Dh, li, om, ex, i0); w = np.abs(t); out = {}; cm = w <= np.median(w)      # contested set: same for every law (HO truth only)
    for n, X in F.items():
        p_ = dJ(X, li, om, ex, i0); ok = (np.sign(p_) == np.sign(t)) & np.isfinite(p_)
        out[n] = dict(weighted=float((w * ok * cm).sum() / max((w * cm).sum(), 1e-300)), plain=float(ok[cm].mean()),
                      weighted_all=float((w * ok).sum() / max(w.sum(), 1e-300)), plain_all=float(ok.mean()), n=int(cm.sum()), n_all=int(len(t)))
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('rd'); p.add_argument('manifest'); p.add_argument('costs'); p.add_argument('out'); p.add_argument('--forecast-dir', default='')
    p.add_argument('--nboot', type=int, default=200); p.add_argument('--nboot-alloc', type=int, default=200); a = p.parse_args()
    man = json.load(open(a.manifest)); cal, ho = man['sets']['cal'], man['sets']['ho']
    assert not set(cal) & set(ho) and not (set(cal) | set(ho)) & set(man['sets']['val'])
    Ac, meta, _ = load(a.rd, cal); Ah, meta_h, _ = load(a.rd, ho); assert meta['L'] == meta_h['L'] and (meta['w0'] == meta_h['w0']).all()
    Tc, Th = tables(Ac), tables(Ah); L, W, w0 = meta['L'], meta['W'], meta['w0']
    assert W == MENU and len(w0) == 768
    i0 = np.array([W.index(int(b)) for b in w0]); ar = np.arange(len(w0))
    c69 = np.maximum(np.load(a.costs)['mean'], 0)
    for k in range(1, 5): c69[:, k] = np.minimum(c69[:, k], c69[:, k - 1])                # clip + isotonic, as the incumbent allocator
    om = c69[ar, i0] / np.maximum(Tc['D'][ar, L.index('HX'), i0], 1e-30)
    F = forecasts(Tc, meta); ex = exchanges(w0)
    res = dict(n_cal=len(cal), n_ho=len(ho), n_exchanges=int(len(ex)), omega_zero_share=float((om == 0).mean()), scores={})
    for lay in ('Q9', 'HX', 'Q3', 'Q5'):
        res['scores'][lay] = score(F, Th['D'], L.index(lay), om, ex, i0)
    prim = res['scores']['Q9']; res['exchange_winner'] = max(LAWS, key=lambda n: prim[n]['weighted'])        # DIAGNOSTIC (review v4 (3))
    top = sorted(prim[n]['weighted'] for n in LAWS); res['exchange_margin'] = top[-1] - top[-2]; res['exchange_tie'] = bool(res['exchange_margin'] < 0.01)
    # ---- PRIMARY (review v4 (3)): allocation-level held-out test. Every competitor -> one plan from CAL by the SAME exact-byte DP (alloc187.dp);
    # scored on HO: J_HO(b) = sum_h omega_h D_HO[h, Q9, b_h]; improvement over HX1017 and regret vs the HO-optimal plan, paired history bootstrap.
    c69i = A.c69_iso(a.costs)
    plans = {nm: A.plan(A.price(F[nm], om, L, c69i)) for nm in LAWS + REFS}; plans['P69'] = A.plan(c69i)
    qi = L.index('Q9'); idx = lambda b: np.array([W.index(int(x)) for x in b])
    J = lambda b, Dt: float((om * Dt[ar, qi, idx(b)]).sum())
    orc = lambda Dt: A.plan(np.nan_to_num(om[:, None] * Dt[:, qi, :], nan=np.inf))
    bstar = orc(Th['D']); JHX = J(A.HX, Th['D']); Jst = J(bstar, Th['D'])
    alloc = {nm: dict(J_HO=J(b, Th['D']), impr=JHX - J(b, Th['D']), regret=J(b, Th['D']) - Jst, share_attainable=(JHX - J(b, Th['D'])) / max(JHX - Jst, 1e-300),
                      moved_vs_HX1017=int((b != A.HX).sum()), bytes=A.by(b)) for nm, b in plans.items()}
    COMP = ['P69'] + LAWS + REFS
    bi = {nm: [] for nm in COMP}; br_ = {nm: [] for nm in COMP}; bbest = {nm: 0 for nm in COMP}
    rngA = np.random.default_rng(1); per_ = {g: np.load(f'{a.rd}/{g}.npz') for g in ho}
    for _ in range(a.nboot_alloc):
        s_ = rngA.choice(ho, len(ho)); acc = {k: sum(per_[g][k].astype(np.float64) for g in s_) for k in ('rerr', 'nst')}
        Db = acc['rerr'] / np.maximum(acc['nst'][:, None, None], 1); jh = J(A.HX, Db); js = J(orc(Db), Db); jj = {nm: J(plans[nm], Db) for nm in COMP}
        for nm in COMP: bi[nm].append(jh - jj[nm]); br_[nm].append(jj[nm] - js)
        bbest[min(COMP, key=lambda nm: jj[nm])] += 1
    for nm in COMP:
        alloc[nm].update(impr_ci=[float(np.percentile(bi[nm], 2.5)), float(np.percentile(bi[nm], 97.5))],
                         regret_ci=[float(np.percentile(br_[nm], 2.5)), float(np.percentile(br_[nm], 97.5))], boot_best_share=bbest[nm] / max(a.nboot_alloc, 1))
    win = min(COMP, key=lambda nm: alloc[nm]['J_HO']); ru = min([nm for nm in COMP if nm != win], key=lambda nm: alloc[nm]['J_HO'])
    dwr = np.array(bi[win]) - np.array(bi[ru])
    res['alloc'] = dict(J_HO_HX1017=JHX, J_HO_oracle=Jst, oracle_moved_vs_HX1017=int((bstar != A.HX).sum()), plans=alloc, winner=win, runner_up=ru,
                        winner_minus_runner_up_impr_ci=[float(np.percentile(dwr, 2.5)), float(np.percentile(dwr, 97.5))],
                        separated=bool(np.percentile(dwr, 2.5) > 0), winner_impr_ci_lo_pos=bool(alloc[win]['impr_ci'][0] > 0),
                        best_analytic=min(LAWS, key=lambda nm: alloc[nm]['J_HO']))
    res['winner'] = win
    # transient sensitivity (review v4 (4), no decision): the same CAL -> plan -> HO pipeline on late-only tables (window writes i >= TRANS)
    Fl = forecasts(dict(Tc, D=Tc['D_late']), meta); pl = {nm: A.plan(A.price(Fl[nm], om, L, c69i)) for nm in LAWS + REFS}; pl['P69'] = plans['P69']
    jl = {nm: J(b, Th['D_late']) for nm, b in pl.items()}; jhl = J(A.HX, Th['D_late']); jsl = J(orc(Th['D_late']), Th['D_late'])
    res['alloc_late'] = dict(trans=TRANS, impr={nm: jhl - v for nm, v in jl.items()}, regret={nm: v - jsl for nm, v in jl.items()}, winner=min(jl, key=jl.get),
                             plan_diff_vs_all_writes={nm: int((pl[nm] != plans[nm]).sum()) for nm in pl})
    if a.forecast_dir:
        os.makedirs(a.forecast_dir, exist_ok=True)
        for nm, b in plans.items(): np.save(f'{a.forecast_dir}/plan_{nm}.npy', b)
    # bootstrap over held-out histories
    rng = np.random.default_rng(0); best = {n: 0 for n in LAWS}; per = {g: np.load(f'{a.rd}/{g}.npz') for g in ho}
    for _ in range(a.nboot):
        s = rng.choice(ho, len(ho)); acc = {k: sum(per[g][k].astype(np.float64) for g in s) for k in ('rerr', 'nst')}
        Db = acc['rerr'] / np.maximum(acc['nst'][:, None, None], 1); sc = score({n: F[n] for n in LAWS}, Db, L.index('Q9'), om, ex, i0)
        best[max(LAWS, key=lambda n: sc[n]['weighted'])] += 1
    res['boot_best_share'] = {n: v / a.nboot for n, v in best.items()}
    # within-head width x layout interaction on HO (the review's first question): ratio Q9/HX at 8 vs 2 bit, per head
    r = Th['D'][:, L.index('Q9'), :] / np.maximum(Th['D'][:, L.index('HX'), :], 1e-30)
    res['within_head_interaction'] = dict(median_ratio_by_width={int(b): float(np.median(r[:, k])) for k, b in enumerate(W)},
                                          median_r8_over_r2=float(np.median(r[:, W.index(8)] / np.maximum(r[:, W.index(2)], 1e-30))),
                                          share_heads_r8_lt_r2=float((r[:, W.index(8)] < r[:, W.index(2)]).mean()))
    res['forecast_log10_err_Q9'] = {n: float(np.nanmedian(np.abs(np.log10(np.maximum(F[n][:, L.index('Q9')], 1e-30) / np.maximum(Th['D'][:, L.index('Q9')], 1e-30)))))
                                    for n in LAWS + REFS}
    if a.forecast_dir:
        os.makedirs(a.forecast_dir, exist_ok=True)
        for n, X in F.items(): np.save(f'{a.forecast_dir}/F_{n}.npy', X)
        np.save(f'{a.forecast_dir}/omega.npy', om); json.dump(dict(layouts=L, widths=W), open(f'{a.forecast_dir}/axes.json', 'w'), default=_jd)
    json.dump(res, open(a.out, 'w'), indent=1, default=_jd); print(json.dumps(res, indent=1, default=_jd))


if __name__ == '__main__': main()
