"""E-0126 p1: engine98y = engine98x (E-0098 exec_22; imported, not edited) with
  1. the state step of PW rows on gdn126._stx: one launch per bit class, one program per (row, head), pass 1 + pass 2 fused (bitwise equal to
     engine98x's cls1 at NW 4 on the exec_15 dump: bench126 eq); switches FQ / FD (numerics-changing speed variants, default OFF);
  2. joint / mixed state plans: env E126_SPLAN = plan .pt (plan118 / plan121 format: {'plan': {layer: (bits [H], w [H, K])}}, widths
     {2, 4, 6, 8, 16, 32}); default = E-0067 gga_plan.pt (S5 rows unchanged);
  3. width-32 heads = fp32 state, uncompressed, in the aux row (gdn126.Lay); no codec work; statecodecs.fit_codes passes them through
     (prompt-end O of those heads = the unrounded fp32 state, = vLLM s32_118's shadow = vLLM's own fp32 prompt-end state);
     their PW queue entries stay zero (as the zero-scale pivot entries of vLLM's codec copy).
Import FIRST (before engine98i / hyb93b), after setting E93_MF.
Switches (env, read at import): E126=1 (0 = engine98x exactly; plans with width 32 then fail), E126_NW=4, E126_FQ=0, E126_FD=0,
  E126_ONE=0 (1 = all classes in one launch, gdn126._sta).
check=True (test126 known): per GDN call (graph off)
  (a) plans without width 32: engine98x's class kernel (cls1) runs on a clone of the store -> bitwise compare (YCMP bytes / o values);
  (b) every plan: the kernel runs with CHK (2-bit heads also write O' to X), then codes oracle: statecodecs.fit_codes(X) of each quantized
      head vs the stored codes (decoded in torch), fp32 heads vs a torch fp32 GDN step of the pre-call state (max |diff|, values differing).
"""
import os, sys
import engine98x as EX                       # first: engine98u -> engine98t -> engine98k ...
import engine98u as EU
import engine98k as EK
import engine98i as EI
import state98f as SF
import packed98 as P
import torch
import gdn126 as G
import gen98 as G98

ON = os.environ.get('E126', '1') == '1'
NW = int(os.environ.get('E126_NW', '4')); FQ = int(os.environ.get('E126_FQ', '0')); FD = int(os.environ.get('E126_FD', '0')); ONE = int(os.environ.get('E126_ONE', '0'))
SPLAN = os.environ.get('E126_SPLAN', '')
# p2: E126_S=1 -> state step on gdn126s (speed variants): E126_RC / E126_DX / E126_WP (0/1), E126_NWC = per-class num_warps "2:4,6:8,..."
S2 = int(os.environ.get('E126_S', '0')); RC = int(os.environ.get('E126_RC', '0')); DX = int(os.environ.get('E126_DX', '0')); WP = int(os.environ.get('E126_WP', '0'))
NWC = {int(x.split(':')[0]): int(x.split(':')[1]) for x in os.environ.get('E126_NWC', '').split(',') if x}
INFO = dict(on=ON, nw=NW, fq=FQ, fd=FD, one=ONE, splan=SPLAN, s=S2, rc=RC, dx=DX, wp=WP, nwc=NWC)
PER = None
if S2:
    import gdn126s as GS
    if os.environ.get('E126_AUTO'):        # "<bench126s json>:<auto_be | auto_nc | auto_max>" -> class-specialised switches
        import json as _js
        _f, _k = os.environ['E126_AUTO'].rsplit(':', 1); PER = GS.per_from(_js.load(open(_f))[_k]); INFO['auto'] = dict(file=_f, key=_k, per=PER)
if PER is not None and os.environ.get('E126_SP', '0') == '1':      # p10 step 2: single-read state codec (gdn126s SP) for the 4 / 6 / 8-bit classes; E126_SPNW = num_warps
    for _c in (4, 6, 8):
        if _c in PER: PER[_c] = dict(PER[_c], sp=1, rc=1, wp=1, nw=int(os.environ.get('E126_SPNW', '8')))
    INFO['sp'] = {c: PER[c] for c in (4, 6, 8) if c in PER}
STATS = dict(y=0, fallback=0)
YCMP = dict(calls=0, o_values=0, o_differ=0, o_max_abs=0.0, bytes={}, numel={})
ORC = dict(calls=0, q_values=0, q_differ=0, q_heads=0, q_heads_differ=0, q_code_step_max=0.0, f32_values=0, f32_differ=0, f32_max_abs=0.0, f32_ref_max=0.0)
EU.INFO['y'] = INFO

# ---- plan selection + width 32 in the torch codec (prompt end)
S98 = G98.S98
if S98.E67 + '/code' not in sys.path: sys.path.insert(0, S98.E67 + '/code')
import statecodecs as C
_fit0 = C.fit_codes


def fit_codes32(x, bits, w, group=32, u=None):
    b32 = (bits == 32)
    if not bool(b32.any()): return _fit0(x, bits, w, group, u)
    out, z, r_full, c, integer = _fit0(x, torch.where(b32, torch.full_like(bits, 16), bits), w, group, u)
    out = torch.where(b32.to(out.device)[None, :, None, None], x.float(), out)
    return out, z, r_full, c, integer


C.fit_codes = fit_codes32
_mm0 = S98.make_method


def make_method(state, model=None, tok=None, plan=None):
    if state == 'S2_GGA_PW' and SPLAN and plan is None: plan = SPLAN
    return _mm0(state, model, tok, plan)


S98.make_method = make_method
SF.Layout = G.Lay                            # FastStore builds its per-layer layouts with width 32 support
_join0 = SF.FastStore.join


def join(s, sl, r, c1):
    """state98f.FastStore.join with width-32 heads (fp32 bits of the prompt-end O in the aux row); other heads as state98f."""
    if s.fast_kind != 'S2_GGA_PW' or not any(32 in L.bits for L in s.lay.values()): return _join0(s, sl, r, c1)
    st = sl.state
    for j, i in enumerate(s.eng_rec):
        rs = c1.layers[i].recurrent_states; key = next(iter(rs)); d = st['S'][j]
        li = s.li_of[j]; assert li == j
        x = s.prefill_pw[li]['O']
        _, z, r_full, c, bits = s.pre_codes[li]; L = s.lay[j]
        for h, (b, co, ao, nb, na) in enumerate(L.heads):
            if b == 32:
                d['aux'][r, ao:ao + na] = x[0, h].float().contiguous().view(torch.float16).reshape(-1); continue
            if b == 16:
                d['aux'][r, ao:ao + na] = x[0, h].half().reshape(-1); continue
            off = (z[0, h] + 3) / 2 if b == 2 else z[0, h] + (2 ** (b - 1) - 1)
            d['codes'][r, co:co + nb] = P.pack_codes(off, b).reshape(-1)
            rr = r_full[0, h][:, ::32] if b == 2 else r_full[0, h][:, :1]
            nr = rr.numel()
            d['aux'][r, ao:ao + nr] = rr.half().reshape(-1); d['aux'][r, ao + nr:ao + na] = c[0, h].half().reshape(-1)
        for n in ('qp', 'qps', 'qv', 'qvs'): d[n][r] = 0
        rs[key] = None


SF.FastStore.join = join
_fused_x = EK.FastStoreK._fused              # engine98x's


def _dec_torch(L, d, rows):
    """stored state of the quantized heads (b < 16) decoded in torch from the layout: {h: [n, K, V]}."""
    out = {}
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        if b >= 16: continue
        code = P.unpack_codes(d['codes'][rows, co:co + nb].reshape(len(rows), SF.KD, -1), b).float()
        z = code * 2 - 3 if b == 2 else code - (2 ** (b - 1) - 1)
        nr = SF.KD * SF.VD // 32 if b == 2 else SF.KD
        rr = d['aux'][rows, ao:ao + nr].float().reshape(len(rows), SF.KD, -1).repeat_interleave(32 if b == 2 else SF.VD, -1)
        cc = d['aux'][rows, ao + nr:ao + na].float()[:, None, :]
        out[h] = (rr * cc) * z
    return out


def _fused_y(s, args, kw):
    sl = s.cur; j = s.cur_j; d = sl.state['S'][j]
    if not (ON and EK.KER == 4 and s.fast_kind != 'BF16' and 'qp' in d):
        STATS['fallback'] += 1; return _fused_x(s, args, kw)
    (q, k, v, g, beta), l2 = EK._args(args, kw)
    m, T, Hk, DK = k.shape; Hh, DV = v.shape[2], v.shape[3]
    assert T == 1 and DK == SF.KD and DV == SF.VD and Hh % Hk == 0, (k.shape, v.shape)
    qc = q.reshape(m * Hk, DK).contiguous(); kc = k.reshape(m * Hk, DK).contiguous(); vc = v.reshape(m * Hh, DV).contiguous()
    gc = g.reshape(-1).contiguous(); bc = beta.reshape(-1).contiguous()
    o = torch.empty(m * Hh, DV, dtype=v.dtype, device=v.device)
    SS = s.SS if s.SS is not None and s.SS.shape[0] == m else s._scratch(Hh)
    EK.STATS['fused'] += 1; STATS['y'] += 1
    L = s.lay[j]; assert L.H == Hh
    chk = bool(s.check)
    if chk:
        act = EI._act_rows(s); ia = torch.as_tensor(act, dtype=torch.long, device=v.device)
        d0 = {n: t.clone() for n, t in d.items()}
        has32 = 32 in L.bits
        if not has32:                         # (a) engine98x cls1 on a clone
            sl.state['S'][j] = d0; s.check = False
            try: o0, _ = _fused_x(s, args, kw); o0 = o0.reshape(m * Hh, DV).clone()
            finally: sl.state['S'][j] = d; s.check = True
            EX.STATS['x'] -= 1; EK.STATS['fused'] -= 1
    if S2:
        if 'f32' in d:                       # p10 K3-LS20: rows in the fp32 phase (mode 0) on the f32 slab, the others on the S plan (mode 1)
            import ls126
            ls126.step_ls(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, SF.M_PW, NW, NWC, PER)
        else:
            GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, SF.M_PW, NW=NW, chk=chk, fq=FQ, fd=FD, dx=DX, wp=WP, rc=RC, nw=NWC, per=PER)
    else:
        G.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, SF.M_PW, NW=NW, chk=chk, fq=FQ, fd=FD, one=ONE)
    if chk:
        if not has32:
            Y = YCMP; Y['calls'] += 1
            a0, a1 = o0.view(m, Hh, DV)[act].float(), o.view(m, Hh, DV)[act].float(); da = (a0 - a1).abs()
            Y['o_values'] += a0.numel(); Y['o_differ'] += int((da > 0).sum()); Y['o_max_abs'] = max(Y['o_max_abs'], float(da.max()) if da.numel() else 0.0)
            for n in d:
                t0, t1 = d0[n][act], d[n][act]
                Y['bytes'][n] = Y['bytes'].get(n, 0) + int((t0.contiguous().view(torch.uint8) != t1.contiguous().view(torch.uint8)).sum())
                Y['numel'][n] = Y['numel'].get(n, 0) + t0.numel() * t0.element_size()
        _oracle(s, j, L, d, d0, SS, ia, m, Hh, kc, vc, gc, bc, l2, Hk)
    return o.view(m, 1, Hh, DV), SS


def _oracle(s, j, L, d, d0, SS, ia, m, Hh, kc, vc, gc, bc, l2, Hk):
    """(b) codes oracle on the kernel's own O' (X) and the fp32-head reference step (live rows ia)."""
    O = ORC; O['calls'] += 1
    X = SS[:m].reshape(m, Hh, SF.KD, SF.VD)[ia]
    bits = torch.tensor(L.bits, device=X.device); qh = [h for h, b in enumerate(L.bits) if b < 16]
    if qh:
        hq = torch.tensor(qh, device=X.device)
        ref, z, r_full, c, integer = _fit0(X[:, hq], bits[hq], L.w[hq], 32, None)
        got = _dec_torch(L, d, ia)
        for i, h in enumerate(qh):
            e = ref[:, i]; gg = got[h]; df = (gg != e)
            O['q_values'] += e.numel(); O['q_differ'] += int(df.sum()); O['q_heads'] += e.shape[0]; O['q_heads_differ'] += int(df.flatten(1).any(-1).sum())
            if bool(df.any()):
                step = (r_full[:, i] * c[:, i]).abs().clamp_min(1e-30)
                O['q_code_step_max'] = max(O['q_code_step_max'], float(((gg - e).abs() / step)[df].max()))
    fh = [h for h, b in enumerate(L.bits) if b == 32]
    if fh:
        REP = Hh // Hk; kf = kc.view(m, Hk, SF.KD).float(); vf = vc.view(m, Hh, SF.VD).float()
        if l2: kf = kf * (1.0 / torch.sqrt((kf * kf).sum(-1, keepdim=True) + 1e-6))
        a = gc.view(m, Hh).float().exp(); be = bc.view(m, Hh).float()
        for h in fh:
            b, co, ao, nb, na = L.heads[h]
            S0 = d0['aux'][ia, ao:ao + na].contiguous().view(torch.float32).reshape(len(ia), SF.KD, SF.VD)
            S1 = d['aux'][ia, ao:ao + na].contiguous().view(torch.float32).reshape(len(ia), SF.KD, SF.VD)
            kh = kf[ia, h // REP]; st = S0 * a[ia, h][:, None, None]
            kv = (st * kh[:, :, None]).sum(1); delta = (vf[ia, h] - kv) * be[ia, h][:, None]
            ref = st + kh[:, :, None] * delta[:, None, :]
            df = (ref - S1).abs()
            O['f32_values'] += ref.numel(); O['f32_differ'] += int((df > 0).sum()); O['f32_max_abs'] = max(O['f32_max_abs'], float(df.max()))
            O['f32_ref_max'] = max(O['f32_ref_max'], float(ref.abs().max()))


EK.FastStoreK._fused = _fused_y
_build_prev = EI.build


def build(*a, **kw):
    eng, ctx = _build_prev(*a, **kw)
    st = eng.state_store
    if isinstance(st, SF.FastStore) and st.fast_kind == 'S2_GGA_PW':
        INFO['plan_hist'] = {}
        for L in st.lay.values():
            for b in L.bits: INFO['plan_hist'][b] = INFO['plan_hist'].get(b, 0) + 1
    eng.e98i = dict(eng.e98i, e98y=INFO)
    return eng, ctx


EI.build = build
