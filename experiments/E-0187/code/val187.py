"""E-0187 step 3 validation gate (FROZEN in step3.md before any replay output; zero free parameters).
Does the offline per-head table reproduce, at each head's OWN HX1017 width, the per-head read errors stage 1 measured in the engine?
Data: replay187 outputs of the 55 validation histories (out/replay/<hid><win>.npz; the table = local error: arm state and exact state driven by
the SAME recorded R0-row inputs) and the stage-1 per-head stats (out/hx_*.jsonl.heads.npz: R0 and Q9 rows vs the in-batch EX row, each row with
its own inputs). Per stratum (T, S) and head, pooled over histories as heads187.py: D = sum rerr / sum nst.
Metrics, per stratum, for HX (vs measured R0) and Q9 (vs measured Q9):
  A1 = median over heads of |log10(D_table / D_measured)|        A2 = Spearman over heads of D_table vs D_measured
  A3 = per HX width class b: |log10(median_b(Q9/HX)_table / median_b(Q9/HX)_measured)|  (the stage-1 width pattern 0.94 ... 0.13)
GATE (frozen): PASS iff in BOTH strata A1 <= 0.10 (a factor 1.26) and A2 >= 0.90 for HX and for Q9, and A3 <= log10(1.25) for every width.
Diagnostics (no gate): parity = the same metrics for rerr_par (HX own width vs the exact path on the EX row's OWN inputs: what stage 1 measured,
up to replay arithmetic; expected A1 << 0.10; if parity passes and the gate fails, the gap is input drift from other layers = cross-head
interaction, D2's 'model cross-head interaction first'); engine snapshot relative errors (HX O / Seff, EX F); determinism of the recorder run's
own R0 stats vs stage 1 (A1 of rec R0 vs hx R0); boundary init_rel (deployed effective state vs the EX row's F0).
Q9 own-input parity (review v4 (4)): 16 histories (first 2 + last 2 of each val job) carry the Q9 row's own record; rerr_parQ9 = replay Q9 at own
width from the Q9 row's own boundary on its own inputs vs the exact path on the EX inputs = what stage 1 measured for Q9. Reported per stratum vs
stage-1 Q9 of the same histories (A1, A2; parity_ok iff A1 <= 0.10 and A2 >= 0.90); a Q9 gate failure is assigned to input drift only if
parity_ok. Transient: width response with all writes vs writes >= 16 only (HX and Q9), reported, no gate.
usage: val187.py REPLAY_DIR STAGE1_OUT_DIR REC_OUT_DIR out.json"""
import sys, glob, os, json
import numpy as np
RD, S1, RO, OUT = sys.argv[1:5]
TH_A1, TH_A2, TH_A3 = 0.10, 0.90, float(np.log10(1.25))


def spear(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


def stage1(pattern, only=None):
    acc = {}
    for f in sorted(glob.glob(pattern)):
        z = np.load(f)
        for k in z.files:
            rid, key = k.split('|'); arm = rid.split('_')[-1]; win = rid.split('_')[0][-1]
            if only is not None and rid.rsplit('_', 1)[0] not in only: continue
            a = acc.setdefault((win, arm), {}); a[key] = a.get(key, 0) + z[k]
    return {k: (v['rerr'] / np.maximum(v['nst'], 1)).reshape(-1) for k, v in acc.items()}


meas = stage1(f'{S1}/hx_[0-9][0-9].jsonl.heads.npz'); recm = stage1(f'{RO}/rec_val_[0-9][0-9].jsonl.heads.npz')
TRANS = 16
tab = {}; meta = {}; q9 = {}; full = {}; q9set = set()
for f in sorted(glob.glob(f'{RD}/*.npz')):
    z = np.load(f); rid = str(z['rid']); win = rid.split('_')[0][-1]
    if not rid.startswith(('c', 'd')) or 'rerr_par' not in z.files: continue          # validation histories carry parity (EX record)
    L = list(z['layouts']); W = list(z['widths']); hd = z['heads']; w0 = z['w0']; nh = len(hd)
    assert nh == 768, ('validation needs all 768 heads', f, nh)
    wi = np.array([W.index(int(b)) for b in w0])
    t = tab.setdefault(win, dict(HX=0, Q9=0, par=0, nst=0, ratio_hx=0)); n_ = z['nst']
    t['HX'] = t['HX'] + z['rerr'][np.arange(nh), L.index('HX'), wi]; t['Q9'] = t['Q9'] + z['rerr'][np.arange(nh), L.index('Q9'), wi]
    t['par'] = t['par'] + z['rerr_par']; t['nst'] = t['nst'] + n_
    fu = full.setdefault(win, dict(rerr=0, late=0, nst=0, nl=0)); fu['rerr'] = fu['rerr'] + z['rerr']; fu['late'] = fu['late'] + z['rerr_late']; fu['nst'] = fu['nst'] + n_; fu['nl'] = fu['nl'] + np.maximum(n_ - TRANS, 0)
    if 'rerr_parQ9' in z.files:                     # own-input Q9 parity sample (review v4 (4))
        g = rid.rsplit('_', 1)[0]; q9set.add(g); u = q9.setdefault(win, dict(loc=0, par=0, nst=0, init=[], snap=[]))
        u['loc'] = u['loc'] + z['rerr'][np.arange(nh), L.index('Q9'), wi]; u['par'] = u['par'] + z['rerr_parQ9']; u['nst'] = u['nst'] + n_
        u['init'] += list(np.atleast_1d(z['parQ_init_rel'])); u['snap'] += [np.nanmedian(z[k]) for k in z.files if k.startswith('snapQ') and np.isfinite(z[k]).any()]
    m = meta.setdefault(win, dict(n=0, init_rel=[], snap={})); m['n'] += 1; m['init_rel'] += list(np.atleast_1d(z['par_init_rel']))
    for k in z.files:
        if k.startswith('snap'): m['snap'].setdefault(k, []).append(np.nanmedian(z[k]) if np.isfinite(z[k]).any() else np.nan)
    meta[win]['w0'] = w0
res = dict(thresholds=dict(A1=TH_A1, A2=TH_A2, A3=TH_A3), strata={}, pass_=True)
for win, t in tab.items():
    w0 = meta[win]['w0']; D = {k: t[k] / np.maximum(t['nst'], 1) for k in ('HX', 'Q9', 'par')}; R = {}
    for name, tv, mv in (('HX', D['HX'], meas[(win, 'R0')]), ('Q9', D['Q9'], meas[(win, 'Q9')]), ('parity_R0', D['par'], meas[(win, 'R0')]),
                         ('determinism_recR0', recm.get((win, 'R0'), np.full(768, np.nan)), meas[(win, 'R0')])):
        ok = (mv > 0) & (tv > 0) & np.isfinite(tv)
        lr = np.log10(tv[ok] / mv[ok])
        R[name] = dict(n_heads=int(ok.sum()), A1=float(np.median(np.abs(lr))) if ok.any() else None, A2=spear(tv[ok], mv[ok]) if ok.sum() > 2 else None,
                       median_log10_ratio=float(np.median(lr)) if ok.any() else None,
                       A1_by_width={int(b): float(np.median(np.abs(lr[w0[ok] == b]))) for b in np.unique(w0[ok])})
    rt = D['Q9'] / np.maximum(D['HX'], 1e-30); rm = meas[(win, 'Q9')] / np.maximum(meas[(win, 'R0')], 1e-30)
    R['A3'] = {int(b): dict(table=float(np.median(rt[w0 == b])), measured=float(np.median(rm[w0 == b])),
                            A3=float(abs(np.log10(np.median(rt[w0 == b]) / np.median(rm[w0 == b]))))) for b in np.unique(w0)}
    gate = (R['HX']['A1'] <= TH_A1 and R['HX']['A2'] >= TH_A2 and R['Q9']['A1'] <= TH_A1 and R['Q9']['A2'] >= TH_A2 and all(v['A3'] <= TH_A3 for v in R['A3'].values()))
    R['gate'] = bool(gate); res['pass_'] = res['pass_'] and gate
    R['n_histories'] = meta[win]['n']; R['init_rel_max'] = float(np.max(meta[win]['init_rel']))
    R['snapshots_median_rel'] = {k: float(np.nanmedian(v)) for k, v in meta[win]['snap'].items()}
    res['strata'][win] = R
# ---- review v4 (4): own-input Q9 parity on the 16-history sample. Measured = stage 1 Q9 rows of the SAME histories (and the recorder run's own
# Q9 rows: determinism). Reading (frozen): parity_Q9 A1 <= TH_A1 and A2 >= TH_A2 in each stratum -> Q9 replay arithmetic agrees with the engine,
# and a gate failure on Q9 may be assigned to input drift (local vs own-input: drift_Q9); parity_Q9 failing -> a Q9-specific replay discrepancy,
# the table is not used, and no cause is assigned.
measQ = stage1(f'{S1}/hx_[0-9][0-9].jsonl.heads.npz', q9set); recQ = stage1(f'{RO}/rec_val_[0-9][0-9].jsonl.heads.npz', q9set)
res['q9_parity'] = {}
for win, u in q9.items():
    w0 = meta[win]['w0']; Dl = u['loc'] / np.maximum(u['nst'], 1); Dp = u['par'] / np.maximum(u['nst'], 1); Rq = {}
    for name, tv, mv in (('parity_Q9', Dp, measQ[(win, 'Q9')]), ('local_Q9_vs_measured', Dl, measQ[(win, 'Q9')]), ('drift_Q9_local_vs_own_input', Dl, Dp),
                         ('determinism_recQ9', recQ.get((win, 'Q9'), np.full(768, np.nan)), measQ[(win, 'Q9')])):
        ok = (mv > 0) & (tv > 0) & np.isfinite(tv) & np.isfinite(mv); lr = np.log10(tv[ok] / mv[ok])
        Rq[name] = dict(n_heads=int(ok.sum()), A1=float(np.median(np.abs(lr))) if ok.any() else None, A2=spear(tv[ok], mv[ok]) if ok.sum() > 2 else None,
                        median_log10_ratio=float(np.median(lr)) if ok.any() else None)
    Rq['parity_ok'] = bool(Rq['parity_Q9']['A1'] is not None and Rq['parity_Q9']['A1'] <= TH_A1 and Rq['parity_Q9']['A2'] >= TH_A2)
    Rq['n_histories'] = sum(1 for g in q9set if g.endswith(win)); Rq['init_rel_max'] = float(np.max(u['init'])) if u['init'] else None
    Rq['snapshot_median_rel'] = float(np.nanmedian(u['snap'])) if u['snap'] else None
    res['q9_parity'][win] = Rq
# ---- review v4 (4): boundary-transient sensitivity. Off-width HX starts from an extra re-encode of O0 (own width does not); Q layouts from the
# charged boundary encode. Width response r(w) = D[L, w] / D[L, w0] per head with all writes vs writes i >= TRANS only; report per width the median
# |log10(r_late / r_all)| over heads (no gate; laws187 also reports its allocation test on late-only tables).
res['transient'] = {}
for win, fu in full.items():
    w0 = meta[win]['w0']; nh_ = len(w0); wi = np.array([[2, 3, 4, 6, 8].index(int(b)) for b in w0]); out_ = {}
    Da = fu['rerr'] / np.maximum(fu['nst'], 1)[:, None, None]; Dl = fu['late'] / np.maximum(fu['nl'], 1)[:, None, None]
    for li_, Lname in ((0, 'HX'), (4, 'Q9')):
        ra = Da[:, li_, :] / np.maximum(Da[np.arange(nh_), li_, wi][:, None], 1e-30); rl = Dl[:, li_, :] / np.maximum(Dl[np.arange(nh_), li_, wi][:, None], 1e-30)
        out_[Lname] = {int(b): float(np.median(np.abs(np.log10(np.maximum(rl[:, k], 1e-30) / np.maximum(ra[:, k], 1e-30)))[wi != k])) for k, b in enumerate([2, 3, 4, 6, 8])}
    res['transient'][win] = dict(median_abs_log10_late_over_all_by_width=out_, trans_steps=TRANS)
res['pass_'] = bool(res['pass_'] and set(tab) == {'T', 'S'})
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=1))
