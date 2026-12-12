"""E-0098 exec_15: engine98k = engine98j (KV group E98_KVG, default 128 here) with the state codec FUSED into the one-token GDN step
(gdn98k). Import FIRST (before engine98i / hyb93b). Switches (env, read at import):
  E98K=1        fused codec step (0 = engine98j's path exactly: state98f decode -> GDN -> encode; the in-process reference)
  E98K_KER=4    S kernel: 4 = _p1 + _p2 (two kernels over (row, head, 32-column block)), 3 = _step_s3 (v2 + cheaper integer work), 2 = _step_s2 (column blocks), 1 = _step_s (whole tile; spills)
  E98K_NW       num_warps of the fused S kernel (default 4 for KER 2, 16 for KER 1)
  E98K_CMP=1    same-input test: at every decode call the engine98j path runs first on a CLONE of the stored state, then the fused
                path on the real store; their outputs and new stored states are compared (CMP dict). The engine continues on the fused
                state. Syncs: tests only (graph off).
  check=True    (build arg) oracle test: stored codes / queue == the codec oracle (statecodecs.fit_codes / statequant fp8_vec) applied to
                the fused kernel's own pre-encode state (state98f's counters in st.mism, + queue).
  E98K_SPL=0    (1 =) attention splits of 1,024 / F positions at tier m, F = min(16, 256 / m) (see attend_arena_k); 0 = engine98j's splits.
Everything else (KV codec g128, ring, W4 cache, tiers, sampler, runners) is engine98j's. FastStore rows (S2_GGA_PW = E-0100 S5, S3_GGA44 = S,
BF16 = Sb) get the fused state step; every row (KV-only R, K, K2 included) gets the per-tier attention splits (E98K_SPL)."""
import os
os.environ.setdefault('E98_KVG', '128')
import engine98j as EJ                       # first: engine98i, KV group
import engine98i as EI
import engine98f as EF
import packed98 as P
import state98f as SF
import torch
import gdn98k as GK

ON = os.environ.get('E98K', '1') == '1'
KER = int(os.environ.get('E98K_KER', '4'))          # 2 = gdn98k._step_s2 (column blocks of 32, pre-encode state via the scratch); 1 = _step_s (whole tile)
NW = int(os.environ.get('E98K_NW', '4' if KER in (2, 3, 4) else '16'))
CMP_ON = os.environ.get('E98K_CMP') == '1'
STATS = dict(fused=0, old=0)
CMP = dict(calls=0, o_values=0, o_differ=0, o_max_abs=0.0, o_sum_abs=0.0, o_ref_max=0.0,
           st_values=0, st_differ=0, st_max_abs=0.0, st_max_rel_head=0.0, heads=0, heads_differ=0,
           q_values=0, q_differ=0, q_max_abs=0.0, by_layer={})
_NAMES = ('query', 'key', 'value', 'g', 'beta')


def _args(args, kw):
    A = dict(zip(_NAMES, args)); A.update((n, kw[n]) for n in _NAMES if n in kw)
    l2 = kw.get('use_qk_l2norm_in_kernel', args[7] if len(args) > 7 else False)
    return [A[n] for n in _NAMES], bool(l2)


class FastStoreK(SF.FastStore):
    def _decode_op(s, cur, args, kw):
        if not ON:
            STATS['old'] += 1; return SF.FastStore._decode_op(s, cur, args, kw)
        if CMP_ON: return s._cmp_step(cur, args, kw)
        if os.environ.get('E98K_AB'): return s._ab_step(args, kw)
        return s._fused(args, kw)

    def _ab_step(s, args, kw):
        """debug (E98K_AB=<dump path>): kernel v1 on a clone of the store, then the configured kernel on the real store; first
        differing call -> its inputs and both outputs saved to the dump path."""
        global KER, NW
        sl = s.cur; j = s.cur_j; d = sl.state['S'][j]
        dd = {n: t.clone() for n, t in d.items()}; d0 = {n: t.clone() for n, t in d.items()}
        sl.state['S'][j] = dd; k0, n0 = KER, NW; KER, NW = 1, 16 if 'qp' in d else 8
        try: o1, _ = s._fused(args, kw); o1 = o1.clone()
        finally: sl.state['S'][j] = d; KER, NW = k0, n0
        o4, SS = s._fused(args, kw)
        AB = CMP.setdefault('ab', dict(calls=0, first=None, o_max=0.0))
        AB['calls'] += 1; dm = float((o1.float() - o4.float()).abs().max()); AB['o_max'] = max(AB['o_max'], dm)
        if AB['first'] is None and dm > 1e-3:
            (q, k, v, g, beta), l2 = _args(args, kw)
            AB['first'] = dict(call=AB['calls'], layer=j, o_max=dm, rows=o1.shape[0])
            torch.save(dict(q=q, k=k, v=v, g=g, beta=beta, l2=l2, store_before=d0, v1_after=dd, kv_after=dict(d), o1=o1, o4=o4.clone(),
                            meta=s.lay[j].meta, w=s.lay[j].w, NB=s.lay[j].NB, NA=s.lay[j].NA, bits=s.lay[j].bits, layer=j), os.environ['E98K_AB'])
            print('[e98k-ab] first mismatch', AB['first'], flush=True)
        return o4, SS

    def _fused(s, args, kw):
        (q, k, v, g, beta), l2 = _args(args, kw)
        m, T, Hk, DK = k.shape; Hh, DV = v.shape[2], v.shape[3]
        assert T == 1 and DK == SF.KD and DV == SF.VD and Hh % Hk == 0, (k.shape, v.shape)
        sl = s.cur; j = s.cur_j; d = sl.state['S'][j]
        qc = q.reshape(m * Hk, DK).contiguous(); kc = k.reshape(m * Hk, DK).contiguous(); vc = v.reshape(m * Hh, DV).contiguous()
        gc = g.reshape(-1).contiguous(); bc = beta.reshape(-1).contiguous()
        o = torch.empty(m * Hh, DV, dtype=v.dtype, device=v.device)
        SS = s.SS if s.SS is not None and s.SS.shape[0] == m else s._scratch(Hh)
        STATS['fused'] += 1
        if s.fast_kind == 'BF16':
            x = d['x']; assert x.shape[0] == m and x.is_contiguous()
            GK._gdn1b[(m * Hh, DV // 32)](qc, kc, vc, gc, bc, x, o, DK ** -0.5, H=Hh, HK=Hk, REP=Hh // Hk, DK=DK, DV=DV, BV=32, L2=l2, num_warps=4)
            return o.view(m, 1, Hh, DV), SS
        L = s.lay[j]; assert L.H == Hh; pw = 'qp' in d
        chk = bool(s.check)
        if chk:
            XO = torch.empty(m * Hh, DK, DV, device=v.device); XS = torch.empty_like(XO)
            AP = torch.zeros(m, SF.M_PW, Hh, DK, device=v.device); PK = torch.zeros(m, Hh, DK, device=v.device)
            if pw: old = {n: d[n].clone() for n in ('qv', 'qvs')}
        else: XO = XS = AP = PK = o
        qa = (d['qp'], d['qps'], d['qv'], d['qvs']) if pw else (d['codes'],) * 4
        if KER == 4:
            X = XO if chk else SS
            nbk = DV // 32; MM = SF.M_PW if pw else 0
            if getattr(s, '_ps', None) is None:
                s._ps = torch.zeros(P.MF * Hh, nbk, DK, device=v.device)
                s._qn = torch.zeros(P.MF * Hh, SF.M_PW, DK, dtype=torch.uint8, device=v.device); s._qns = torch.zeros(P.MF * Hh, SF.M_PW, device=v.device)
            ps, qn, qns = s._ps[:m * Hh], s._qn[:m * Hh], s._qns[:m * Hh]
            GK._p1[(m * Hh, nbk)](qc, kc, vc, gc, bc, o, L.meta, d['codes'], d['aux'], L.NB, L.NA, *qa, X, ps, qn, qns, XS, AP, PK, DK ** -0.5,
                                  H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=l2, CHECK=chk, CB=32, num_warps=NW, enable_fp_fusion=False)
            GK._p2[(m * Hh, nbk)](kc, vc, bc, L.meta, L.w, d['codes'], d['aux'], L.NB, L.NA, *qa, X, ps, qn, qns,
                                  H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=l2, CB=32, num_warps=NW, enable_fp_fusion=False)
        elif KER in (2, 3):
            X = XO if chk else SS
            assert X.is_contiguous() and X.numel() == m * Hh * DK * DV
            (GK._step_s3 if KER == 3 else GK._step_s2)[(m * Hh,)](qc, kc, vc, gc, bc, o, L.meta, L.w, d['codes'], d['aux'], L.NB, L.NA, *qa, X, XS, AP, PK, DK ** -0.5,
                                   H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=SF.M_PW if pw else 0, L2=l2, CHECK=chk, CB=32, num_warps=NW, enable_fp_fusion=False)
        else:
            GK._step_s[(m * Hh,)](qc, kc, vc, gc, bc, o, L.meta, L.w, d['codes'], d['aux'], L.NB, L.NA, *qa, XO, XS, AP, PK, DK ** -0.5,
                                  H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=SF.M_PW if pw else 0, L2=l2, CHECK=chk, num_warps=NW, enable_fp_fusion=False)
        if chk:
            s._cmp_codec(j, d, XO.view(m, Hh, DK, DV), XS.view(m, Hh, DK, DV))
            if pw: s._cmp_queue(j, d, AP, PK, vc.view(m, Hh, DV).float(), old)
        return o.view(m, 1, Hh, DV), SS

    def _cmp_codec(s, j, d, x, src16):
        """engine98i's oracle counters + the size of each difference in units of the oracle's own code step (r_full * c per value):
        code_step_max, and how many differing heads differ by at most 1 step."""
        import statecodecs as C
        EI._cmp_codec(s, j, d, x, src16)
        bits, w = s.base._pd.get((j, s.dev)) or (s.base.plan[j][0].to(s.dev), s.base.plan[j][1].to(s.dev))
        ref, z, r_full, c, integer = C.fit_codes(x, bits, w, s.base.group, None)
        piv = (bits == 16)[None, :, None, None]
        ref = torch.where(piv, src16.half().float(), ref)
        act = EI._act_rows(s); got = s._dec_plain(j, d)[act]; e = ref[act]
        stp = (r_full * c[..., None, :]).abs()[act] if c.dim() == r_full.dim() - 1 else (r_full * c).abs()[act]
        dz = ((got - e).abs() / stp.clamp_min(1e-30)).masked_fill(piv.expand_as(ref)[act], 0.0)
        hz = dz.flatten(2).amax(-1)
        s.mism['code_step_max'] = max(s.mism.get('code_step_max', 0.0), float(hz.max()) if hz.numel() else 0.0)
        s.mism['heads_le1step'] = s.mism.get('heads_le1step', 0) + int(((hz > 0) & (hz <= 1.001)).sum())
        s.mism['heads_gt1step'] = s.mism.get('heads_gt1step', 0) + int((hz > 1.001).sum())

    def _cmp_queue(s, j, d, AP, PK, vf, old):
        piv = (s.lay[j].meta[:, 0] == 16); live = (~piv)[None, :, None].float()
        fv = SF._fp8_vec
        got_p = SF.fp8_vals(d['qp'], d['qps']); got_v = SF.fp8_vals(d['qv'], d['qvs'])
        ref_p = [fv(AP[:, i + 1]) for i in range(SF.M_PW - 1)] + [fv(PK) * live]
        ref_v = [SF.fp8_vals(old['qv'][:, i + 1], old['qvs'][:, i + 1]) for i in range(SF.M_PW - 1)] + [fv(vf) * live]
        for i in range(SF.M_PW):
            s.mism['queue'] += int((got_p[:, i] != ref_p[i]).sum()) + int((got_v[:, i] != ref_v[i]).sum())
            s.mism['queue_values'] += ref_p[i].numel() + ref_v[i].numel()

    def _cmp_step(s, cur, args, kw):
        """engine98j path on a clone of the store, then the fused path on the real store; compare o and the stored state / queue."""
        sl = s.cur; j = s.cur_j; d = sl.state['S'][j]
        dd = {n: t.clone() for n, t in d.items()}
        sl.state['S'][j] = dd
        try:
            o0, _ = SF.FastStore._decode_op(s, cur, args, kw); o0 = o0.clone()
        finally:
            sl.state['S'][j] = d
        o1, SS = s._fused(args, kw)
        act = [r for r in range(o1.shape[0]) if s.cur.items[r] is not None]
        a0, a1 = o0[act].float(), o1[act].float(); da = (a0 - a1).abs()
        C = CMP; C['calls'] += 1; C['o_values'] += a0.numel(); C['o_differ'] += int((da > 0).sum())
        C['o_max_abs'] = max(C['o_max_abs'], float(da.max())); C['o_sum_abs'] += float(da.sum()); C['o_ref_max'] = max(C['o_ref_max'], float(a0.abs().max()))
        if s.fast_kind == 'BF16':
            x0, x1 = dd['x'][act].float(), d['x'][act].float()
        else:
            x0 = s._dec_plain(j, dd)[act]; x1 = s._dec_plain(j, d)[act]
        dx = (x0 - x1).abs()
        C['st_values'] += x0.numel(); C['st_differ'] += int((dx > 0).sum()); C['st_max_abs'] = max(C['st_max_abs'], float(dx.max()))
        hm = x0.abs().flatten(2).amax(-1).clamp_min(1e-30); rel = dx.flatten(2).amax(-1) / hm
        C['st_max_rel_head'] = max(C['st_max_rel_head'], float(rel.max())); C['heads'] += rel.numel(); C['heads_differ'] += int((rel > 0).sum())
        if 'qp' in d:
            for n, sn in (('qp', 'qps'), ('qv', 'qvs')):
                q0 = SF.fp8_vals(dd[n], dd[sn])[act]; q1 = SF.fp8_vals(d[n], d[sn])[act]; dq = (q0 - q1).abs()
                C['q_values'] += q0.numel(); C['q_differ'] += int((dq > 0).sum()); C['q_max_abs'] = max(C['q_max_abs'], float(dq.max()))
        tr = C.setdefault('trace', [])
        if len(tr) < 40 and (float(da.max()) > 1e-2 or float(rel.max()) > 0.7):    # the first calls where the paths part
            tr.append(dict(call=C['calls'], layer=j, o_max_abs=float(da.max()), o_ref_max=float(a0.abs().max()), st_max_rel_head=float(rel.max()),
                           head=int(rel.flatten().argmax()) % rel.shape[1], st_ref_max=float(x0.abs().max())))
        bl = C['by_layer'].setdefault(j, dict(calls=0, heads=0, heads_differ=0, st_max_rel_head=0.0, o_max_abs=0.0))
        bl['calls'] += 1; bl['heads'] += rel.numel(); bl['heads_differ'] += int((rel > 0).sum())
        bl['st_max_rel_head'] = max(bl['st_max_rel_head'], float(rel.max())); bl['o_max_abs'] = max(bl['o_max_abs'], float(da.max()))
        return o1, SS


# ================================================================================================ attention: splits per tier
# exec_15 op tables (RTXPro6000, 1K context): the arena split kernel is 7.2 of 20 ms per step at 8 rows (0.9 ms per layer: 32 programs,
# each walking a 1,024-position split in 32 serial tiles) and 21 of 45 ms at 128 rows. Splits of SPLIT / F positions, F = 256 / m
# (2 at 128 rows .. 16 at 8 rows, 1 at m >= 256), give F times more programs; the merge reads F times more partials. Numerics: other
# partial grouping (fp32 merge), like the tier-dependent cuBLAS GEMMs already. E98K_SPL=1 turns it on (default 0 = engine98j's attend_arena_j).
SPLF = os.environ.get('E98K_SPL', '0') == '1'           # exec_15: opt-in until its acceptance (E-0098-x15-spl-h2) is read
_attend_j = EI.attend_arena_i


def spl_factor(m):
    return max(1, min(16, 256 // m)) if SPLF else 1


def attend_arena_k(qr, Ly, meta, done, lens, scaling, nsp):
    MF_ = qr.shape[0]; F = spl_factor(MF_)
    if F == 1: return _attend_j(qr, Ly, meta, done, lens, scaling, nsp)
    Hh, D = qr.shape[1], qr.shape[2]; nkv = Ly.nkv; R = Hh // nkv; RP = 16; WR = Ly.wk.shape[2]; spl = EF.SPLIT // F
    assert spl % 32 == 0 and WR == 2 * EJ.KVG
    nsp2 = nsp * F; qf = qr.contiguous(); nrp = WR // EJ.RING_PART; nst = nsp2 + nrp
    MO = torch.empty(MF_ * nkv * nst * RP, device=qr.device, dtype=torch.float32); LO = torch.empty_like(MO)
    OO = torch.empty(MF_ * nkv * nst * RP, D, device=qr.device, dtype=torch.float32)
    ak, av = Ly.ak, Ly.av
    EJ._attn_split_j[(MF_ * nkv, nsp2)](qf, ak.view(torch.int32), ak.view(torch.bfloat16), av.view(torch.int32), av.view(torch.bfloat16), meta, done,
                                        MO, LO, OO, ak.shape[1] // 4, av.shape[1] // 4, float(scaling), EF._INV[2], EF._INV[3], EF._INV[4], EF._INV[8], nst,
                                        NKV=nkv, D=D, R=R, RP=RP, BT=32, SPL=spl, GQ=EJ.KVG, num_warps=4, enable_fp_fusion=False)
    EJ._attn_ring_j[(MF_ * nkv, nrp)](qf, Ly.wk, Ly.wv, done, lens, MO, LO, OO, float(scaling), nsp2, nst,
                                      NKV=nkv, D=D, R=R, RP=RP, BT=32, WR=WR, PART=EJ.RING_PART, num_warps=4, num_stages=1, enable_fp_fusion=False)
    out = torch.empty(MF_, Hh, D, device=qr.device, dtype=torch.float32)
    EJ._attn_merge_j[(MF_ * nkv,)](MO, LO, OO, done, out, nsp2, nst, NRP=nrp, NKV=nkv, D=D, R=R, RP=RP, SPL=spl, num_warps=4, enable_fp_fusion=False)
    return out


if ON and SPLF and EJ.KVG != 32: EI.attend_arena_i = attend_arena_k

_build_j = EI.build


def build(*a, **kw):
    eng, ctx = _build_j(*a, **kw)
    st = eng.state_store
    if isinstance(st, SF.FastStore) and not isinstance(st, FastStoreK): st.__class__ = FastStoreK
    eng.e98i = dict(eng.e98i, e98k=dict(on=ON, ker=KER, nw=NW, spl=bool(ON and SPLF), splf={m: spl_factor(m) for m in (256, 128, 64, 32, 16, 8)}, cmp=CMP_ON, fused_kind=getattr(st, 'fast_kind', None)))
    return eng, ctx


EI.build = build


def takeover():
    """route engine98f.build / engine98g.build to this build (exec_10..13 test scripts)."""
    EI.takeover()
