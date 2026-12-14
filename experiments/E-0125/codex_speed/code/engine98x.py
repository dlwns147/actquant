"""E-0098 exec_22: engine98x = engine98u with exec_21's class kernel (gdn98x `cls1`) for the fused GDN + GGA+PW state step.
Import FIRST (before engine98i / hyb93b), after setting E93_MF. Imports engine98u (-> engine98t -> engine98k ...), then replaces
FastStoreK._fused for PW rows (S2_GGA_PW: S5 / K3S5 / K2S5) under KER 4:
  per layer, heads are grouped by bit width (Layout.bits; class head lists precomputed at build, no sync in the step);
  pass 1: one _p1x launch per class (b constexpr); 2-bit heads encode in place (ONE: row factor per 32-column group = per block);
  pass 2: one _p2x launch per class (2-bit heads: queue shift only, ENC = 2).
Everything else (S3 / Sb rows, KV arms, scheduler, sampler) is engine98u's. Stored-code layout unchanged.
Switches (env, read at import):
  E98X=1          class kernel on (0 = engine98u exactly)
  E98X_ONE=1      one-pass 2-bit encode (0 = `cls`: 2-bit heads also go through X / pass 2)
  E98X_NW=4       num_warps of _p1x / _p2x (2 changes codes on quantized heads: exec_21; needs its own oracle run)
  check=True      (build arg, test15 known) per GDN call: (1) gdn98k v4 (_p1 CHECK=True + _p2) runs on a CLONE of the stored state and
                  yields the pre-encode O' (XO), pivot S (XS) and queue terms (AP, PK); (2) the class kernel runs on the real store;
                  (3) the store is compared with the codec oracle statecodecs.fit_codes(XO) (engine98k._cmp_codec / _cmp_queue: st.mism),
                  and bitwise with the v4 clone (XCMP: bytes differing per tensor, o values differing). The class kernel's own O' is
                  bitwise v4's on quantized heads (exec_21 eq), so v4's O' is the kernel's own pre-encode state there.
"""
import os
import engine98u as EU                       # first: E98T_K=1, engine98t / engine98k / engine98j ...
import engine98k as EK
import engine98i as EI
import state98f as SF
import packed98 as P
import torch
import gdn98k as GK
import gdn98x as GX

ON = os.environ.get('E98X', '1') == '1'
ONE = os.environ.get('E98X_ONE', '1') == '1'
NW = int(os.environ.get('E98X_NW', '4'))
STATS = dict(x=0, fallback=0)
XCMP = dict(calls=0, o_values=0, o_differ=0, o_max_abs=0.0, bytes={}, numel={}, piv_aux_bytes=0, q_aux_bytes=0)
INFO = dict(on=ON, one=ONE, nw=NW)
EU.INFO['x'] = INFO
_fused_u = EK.FastStoreK._fused                # engine98u's (falls back to engine98k's)


def classes(L):
    """[(bit class, int32 head list on the layout's device)], ascending class; cached on the Layout."""
    if getattr(L, 'xcls', None) is None:
        L.xcls = [(c, torch.tensor([h for h, b in enumerate(L.bits) if b == c], dtype=torch.int32, device=L.meta.device)) for c in sorted(set(L.bits))]
    return L.xcls


def _aux_piv_mask(L, NA):
    if getattr(L, 'xpiv', None) is None:
        mk = torch.zeros(NA, dtype=torch.bool, device=L.meta.device)
        for h, (b, co, ao, nb, na) in enumerate(L.heads):
            if b == 16: mk[ao:ao + na] = True
        L.xpiv = mk
    return L.xpiv


def _fused_x(s, args, kw):
    sl = s.cur; j = s.cur_j; d = sl.state['S'][j]
    if not (ON and EK.KER == 4 and not EU.NOX and s.fast_kind != 'BF16' and 'qp' in d):
        STATS['fallback'] += 1; return _fused_u(s, args, kw)
    (q, k, v, g, beta), l2 = EK._args(args, kw)
    m, T, Hk, DK = k.shape; Hh, DV = v.shape[2], v.shape[3]
    assert T == 1 and DK == SF.KD and DV == SF.VD and Hh % Hk == 0, (k.shape, v.shape)
    qc = q.reshape(m * Hk, DK).contiguous(); kc = k.reshape(m * Hk, DK).contiguous(); vc = v.reshape(m * Hh, DV).contiguous()
    gc = g.reshape(-1).contiguous(); bc = beta.reshape(-1).contiguous()
    o = torch.empty(m * Hh, DV, dtype=v.dtype, device=v.device)
    SS = s.SS if s.SS is not None and s.SS.shape[0] == m else s._scratch(Hh)
    EK.STATS['fused'] += 1; STATS['x'] += 1
    L = s.lay[j]; assert L.H == Hh
    nbk = DV // 32; MM = SF.M_PW; sc = DK ** -0.5; REP = Hh // Hk
    if getattr(s, '_ps', None) is None:
        s._ps = torch.zeros(P.MF * Hh, nbk, DK, device=v.device)
        s._qn = torch.zeros(P.MF * Hh, SF.M_PW, DK, dtype=torch.uint8, device=v.device); s._qns = torch.zeros(P.MF * Hh, SF.M_PW, device=v.device)
    ps, qn, qns = s._ps[:m * Hh], s._qn[:m * Hh], s._qns[:m * Hh]
    chk = bool(s.check)
    if chk:                                      # v4 on a clone: oracle inputs + bitwise reference
        d0 = {n: t.clone() for n, t in d.items()}; old = {n: d[n].clone() for n in ('qv', 'qvs')}
        XO = torch.empty(m * Hh, DK, DV, device=v.device); XS = torch.empty_like(XO)
        AP = torch.zeros(m, SF.M_PW, Hh, DK, device=v.device); PK = torch.zeros(m, Hh, DK, device=v.device)
        o0 = torch.empty_like(o); qa0 = (d0['qp'], d0['qps'], d0['qv'], d0['qvs'])
        GK._p1[(m * Hh, nbk)](qc, kc, vc, gc, bc, o0, L.meta, d0['codes'], d0['aux'], L.NB, L.NA, *qa0, XO, ps, qn, qns, XS, AP, PK, sc,
                              H=Hh, HK=Hk, REP=REP, K=DK, V=DV, M=MM, L2=l2, CHECK=True, CB=32, num_warps=EK.NW, enable_fp_fusion=False)
        GK._p2[(m * Hh, nbk)](kc, vc, bc, L.meta, L.w, d0['codes'], d0['aux'], L.NB, L.NA, *qa0, XO, ps, qn, qns,
                              H=Hh, HK=Hk, REP=REP, K=DK, V=DV, M=MM, L2=l2, CB=32, num_warps=EK.NW, enable_fp_fusion=False)
    qa = (d['qp'], d['qps'], d['qv'], d['qvs'])
    cls = classes(L)
    for c, hl in cls:
        nc = hl.numel()
        GX._p1x[(m * nc, nbk)](qc, kc, vc, gc, bc, o, L.meta, d['codes'], d['aux'], L.NB, L.NA, *qa, SS, ps, qn, qns, o, hl, sc,
                               H=Hh, HK=Hk, REP=REP, K=DK, V=DV, M=MM, L2=l2, CB=32, NC=nc, BC=c, HOIST=False,
                               DEC=1, QAP=1, QLOOP=1, PWT=1, WX=1, W=L.w, ONE=(ONE and c == 2), num_warps=NW, enable_fp_fusion=False)
    for c, hl in cls:
        nc = hl.numel()
        GX._p2x[(m * nc, nbk)](kc, vc, bc, L.meta, L.w, d['codes'], d['aux'], L.NB, L.NA, *qa, SS, ps, qn, qns, hl,
                               H=Hh, HK=Hk, REP=REP, K=DK, V=DV, M=MM, L2=l2, CB=32, NC=nc, BC=c, ENC=2 if (ONE and c == 2) else 1, QSH=1,
                               num_warps=NW, enable_fp_fusion=False)
    if chk:
        act = EI._act_rows(s)
        X = XCMP; X['calls'] += 1
        a0, a1 = o0.view(m, Hh, DV)[act].float(), o.view(m, Hh, DV)[act].float(); da = (a0 - a1).abs()
        X['o_values'] += a0.numel(); X['o_differ'] += int((da > 0).sum()); X['o_max_abs'] = max(X['o_max_abs'], float(da.max()) if da.numel() else 0.0)
        for n in d:
            t0, t1 = d0[n][act], d[n][act]
            X['bytes'][n] = X['bytes'].get(n, 0) + int((t0.contiguous().view(torch.uint8) != t1.contiguous().view(torch.uint8)).sum())
            X['numel'][n] = X['numel'].get(n, 0) + t0.numel() * t0.element_size()
        pm = _aux_piv_mask(L, L.NA)
        da_ = (d0['aux'][act].view(torch.int16) != d['aux'][act].view(torch.int16))
        X['piv_aux_bytes'] += 2 * int(da_[:, pm].sum()); X['q_aux_bytes'] += 2 * int(da_[:, ~pm].sum())
        s._cmp_codec(j, d, XO.view(m, Hh, DK, DV), XS.view(m, Hh, DK, DV))
        vf = vc.view(m, Hh, DV).float()
        s._cmp_queue(j, d, AP, PK, vf, old)
        # controls: the same queue oracle on the v4 clone (all rows), and both on the live rows only
        mm = s.mism; ia = torch.as_tensor(act, dtype=torch.long, device=v.device)
        try:
            for key, dd, rows in (('q_v4_all', d0, None), ('q_x_act', d, ia), ('q_v4_act', d0, ia)):
                c = X.setdefault(key, dict(queue=0, queue_values=0)); s.mism = c
                if rows is None: s._cmp_queue(j, dd, AP, PK, vf, old)
                else: s._cmp_queue(j, {n: t[rows] for n, t in dd.items()}, AP[rows], PK[rows], vf[rows], {n: t[rows] for n, t in old.items()})
        finally: s.mism = mm
    return o.view(m, 1, Hh, DV), SS


EK.FastStoreK._fused = _fused_x

_build_prev = EI.build


def build(*a, **kw):
    eng, ctx = _build_prev(*a, **kw)
    st = eng.state_store
    if isinstance(st, SF.FastStore):
        for L in st.lay.values(): classes(L)
    eng.e98i = dict(eng.e98i, e98x=INFO)
    return eng, ctx


EI.build = build
