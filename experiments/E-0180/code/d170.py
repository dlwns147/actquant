"""E-0170 engine glue for the subtractive-dither codec (env E170_DM = 0 off | 1 quad | 2 iid; E170_SEEDBASE = engine seed for the iid sequence seed).
Import after engine98y, call install() before the engine is built.  With E170_DM = 0 nothing is changed (no buffer, no extra kernel argument, no wrapper behaviour).
Encode count t of a sequence (per layer):  prefill: 0, 1, ... one per base.quantize call of the prompt (piece ends and the prompt-end encode, in the order they happen), counted by TC in
  python (HF path, one prompt per forward); join copies the count into the device row TT[layer, row]; each decode step reads t = TT (the encode count of this step), decodes the stored state
  with the phase of t - 1 and encodes with the phase of t; the engine adds 1 to TT[layer] after the layer's launches (in the graph).  TT is 4 bytes per (layer, row) of scheduler bookkeeping,
  not state bytes (the codes / aux / queue arrays are unchanged).  Sequence seed (iid only) SB[row] = FNV-1a hash of the prompt ids xor E170_SEEDBASE."""
import os, torch
DM = int(os.environ.get('E170_DM', '0')); SEEDBASE = int(os.environ.get('E170_SEEDBASE', '0')) & 0xFFFFFFFF
TEST = os.environ.get('E170_TEST', '0') == '1'
ORL = [int(x) for x in os.environ.get('E170_ORL', '0,11,23').split(',')]
NLAY = [0]; TC = {}; CUR = dict(layer=None, t=0, seed=0, L=0); TT = None; SB = None; LAST = {}; JOINS = dict(rows=0, layers_checked=0)


def seed_of(ids):
    h = 2166136261
    for t in ids: h = ((h ^ (int(t) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return (h ^ SEEDBASE) & 0xFFFFFFFF


def _s32(x): return x - (1 << 32) if x >= (1 << 31) else x


def dither_d(t, key, seed):
    import dithlib170 as D
    if DM == 0: return torch.zeros(key.shape, dtype=torch.float32, device=key.device)
    if DM in (5, 7): return D.u_weyl(t, key) - 0.5      # E-0180: DM 7 = weylsd, same phase          # E-0175: Weyl (u = d + 1/2)
    if DM in (2, 6): return D.dither_iid(t, key, seed)  # iid hash; 6 = plain SR (u = d + 1/2)
    return D.dither_quad(t, D.psi32(key))


def fit_dither(x, bits, w, layer, t, seed, base_fit, group=32, u=None):
    """statecodecs.fit_codes format (dec, z, rf, c, integer); width-2 heads dithered with the phase of encode count t."""
    import dithlib170 as D
    dec, zz, rf, cc, integer = base_fit(x, bits, w, group, u)
    two = (bits.to(x.device) == 2)
    if DM == 0 or not bool(two.any()): return dec, zz, rf, cc, integer
    xf = x.float(); s = rf * cc; B, H, K, V = xf.shape
    key = D.keys(layer, torch.arange(H), K, V, x.device)
    d = dither_d(t, key, seed)
    z2, dec2 = D.enc_mode(DM, xf, s, d)
    sel = two[None, :, None, None]
    return torch.where(sel, dec2, dec), torch.where(sel, z2, zz), rf, cc, integer


def _summary():
    import json
    print('[d170] DM', DM, 'joins', json.dumps(JOINS), 'ORD', json.dumps(ORD), flush=True)


def install():
    """patch statecodecs.fit_codes (prefill encodes), the build (quantize counter, prefill hook), join (row counters), engine98y's oracle (test mode)."""
    if DM == 0: return
    import atexit; atexit.register(_summary)
    import statecodecs as C, engine98i as EI, state98f as SF, packed98 as P
    base_fit = C.fit_codes

    def fit_codes_d(x, bits, w, group=32, u=None):
        return fit_dither(x, bits, w, CUR['layer'], CUR['t'], CUR['seed'], base_fit, group, u)
    C.fit_codes = fit_codes_d
    def patch_join():
        j0 = SF.FastStore.join

        def join(s, sl, r, c1):
            global TT, SB
            out = j0(s, sl, r, c1)
            if s.fast_kind != 'S2_GGA_PW': return out
            nl = len(s.eng_rec)
            if TT is None: TT = torch.zeros(P.MF, dtype=torch.int32, device=s.dev); SB = torch.zeros(P.MF, dtype=torch.int32, device=s.dev) if DM in (2, 6) else TT; NLAY[0] = nl
            ch = int(os.environ.get('E169_CHUNK', '0')) or CUR['L']; nexp = -(-CUR['L'] // ch)          # encodes of the prefill: one per piece (the last piece is the prompt-end encode)
            for j in range(nl):
                assert TC.get(j) == nexp, ('E-0170: prefill encode count of layer', j, TC.get(j), 'expected', nexp, 'L', CUR['L'])
                TT[r] = TC[j]; JOINS['layers_checked'] += 1       # E-0175: one shared count per row (all layers' counts are asserted equal above)
            JOINS['rows'] += 1
            if DM in (2, 6): SB[r] = _s32(CUR['seed'])
            if TEST:                    # HF-side recon of the prompt-end state (phase t_pe) == torch decode of the joined codes with the kernel-side phase TT - 1 (bitwise)
                for j in range(nl):
                    L = s.lay[j]; x = s.prefill_pw[j]['O']; dd = sl.state['S'][j]
                    for h, b in enumerate(L.bits):
                        if b != 2: continue
                        got = _dec_codes(L, dd, [r], h, [int(TT[r]) - 1], [int(SB[r])], j)[0][0]
                        ORD['join_values'] = ORD.get('join_values', 0) + got.numel(); ORD['join_differ'] = ORD.get('join_differ', 0) + int((got != x[0, h].float()).sum())
                ORD['join_rows'] = ORD.get('join_rows', 0) + 1
            return out
        if not getattr(SF.FastStore.join, '_d170', False):
            join._d170 = True; SF.FastStore.join = join
    b0 = EI.build

    def build(*a, **kw):
        eng, ctx = b0(*a, **kw)
        patch_join()
        st = eng.state_store
        if isinstance(st, SF.FastStore) and st.fast_kind == 'S2_GGA_PW':
            inner = st.base.quantize

            def q(S, layer):
                CUR['layer'] = layer; CUR['t'] = TC.get(layer, 0)
                out = inner(S, layer); TC[layer] = CUR['t'] + 1; return out
            st.base.quantize = q
            pf = eng.prefill

            def prefill(ids, *aa, **kk):
                TC.clear(); CUR['seed'] = seed_of(ids); CUR['L'] = len(ids)
                return pf(ids, *aa, **kk)
            eng.prefill = prefill
        return eng, ctx
    EI.build = build
    if TEST:
        import engine98y as EY
        EY._oracle = lambda s, j, L, d, d0, *a: oracle(s, j, L, d, PRE.get(j, d0), *a)


PRE = {}


def kw(j, d=None):
    if DM == 0: return {}
    if TEST:
        LAST[j] = TT.clone()
        if d is not None: PRE[j] = {n: t.clone() for n, t in d.items()}      # the pre-call state (engine98y's own check runs engine98x's kernel on a clone first, which advances d0)
    return dict(dm=DM, tt=TT, sb=SB, ly=j)


def after(j):
    if DM and j == NLAY[0] - 1: TT.add_(1)        # E-0175: the shared count advances after the last layer's launch of the step (in the graph)


# ---------------------------------------------------------------- test-mode oracle (check=True, graph off)
ORD = dict(calls=0, enc_values=0, enc_stage_differ=0, enc_full_differ=0, enc_full_heads=0, enc_full_heads_differ=0, rf_c_heads_differ=0, dec_values=0, dec_differ=0, dec_max=0.0,
           step_values=0, step_big=0, step_max_rel=0.0, step_nonzero=0, rows=0)


def _dec_codes(L, d, rows, h, tl_, sd_, layer, dither=True):
    """torch decode of the stored codes of head h (width 2) for rows: [n, K, V], phase of the counts tl_ (list per row)."""
    import dithlib170 as D, packed98 as P, state98f as SF
    b, co, ao, nb, na = L.heads[h]; n = len(rows)
    code = P.unpack_codes(d['codes'][rows, co:co + nb].reshape(n, SF.KD, -1), b).float(); z = code * 2 - 3
    nr = SF.KD * SF.VD // 32
    rr = d['aux'][rows, ao:ao + nr].float().reshape(n, SF.KD, -1).repeat_interleave(32, -1); cc = d['aux'][rows, ao + nr:ao + na].float()[:, None, :]
    s = rr * cc
    key = D.keys(layer, torch.tensor([h]), SF.KD, SF.VD, s.device)[0]
    dd = torch.stack([dither_d(int(t), key, int(sd) & 0xFFFFFFFF) for t, sd in zip(tl_, sd_)])
    return D.dec_mode(DM, s, z, dd), s, z, dd


def oracle(s, j, L, d, d0, SS, ia, m, Hh, kc, vc, gc, bc, l2, Hk):
    """E-0170 oracle for the dither modes (replaces engine98y._oracle).  t_row = TT before this call (the encode count of this step).
    (1) stage check: expected = dither-encode of the kernel's own O' tile X with the kernel's stored (rr, c) (decoded back) == decode of the stored codes: exact, 0 expected.
    (2) full check: expected = the reference fit (ref163.fit_parts) of X, then the same dithered stage, vs the stored decode: unequal only where rf / c differ (the rtn classes of E-0168).
    (3) decode path: the previous state decoded in torch with the phase of t - 1 (+ queue) -> O' reference tile vs X (kernel's decode in the same step)."""
    import dithlib170 as D, ref163 as RF, state98f as SF
    if j not in ORL: return                     # the oracle loops over heads in python: layers E170_ORL only (default 0, 11, 23)
    O = ORD; O['calls'] += 1
    rows = [int(r) for r in ia]; tl_ = [int(LAST[j][r]) for r in rows]; sd_ = [int(SB[r]) for r in rows]
    X = SS[:m].reshape(m, Hh, SF.KD, SF.VD)[ia]
    for h, b in enumerate(L.bits):
        if b != 2: continue
        got, s_st, z_st, dd = _dec_codes(L, d, rows, h, tl_, sd_, j)              # stored after this step (phase of t)
        Xh = X[:, h]
        exp1 = D.enc_mode(DM, Xh, s_st, dd)[1]
        O['enc_values'] += exp1.numel(); O['enc_stage_differ'] += int((exp1 != got).sum())
        bits = torch.tensor([2], dtype=torch.int32, device=X.device); w = L.w[h:h + 1]
        dec, rf, cc, zz = RF.fit_parts(Xh[:, None].contiguous(), bits, w)
        sref = (rf * cc[:, :, None, :])[:, 0]
        exp2 = D.enc_mode(DM, Xh, sref, dd)[1]; df = (exp2 != got)
        O['enc_full_differ'] += int(df.sum()); O['enc_full_heads'] += len(rows); O['enc_full_heads_differ'] += int(df.flatten(1).any(-1).sum())
        O['rf_c_heads_differ'] += int((sref != s_st).flatten(1).any(-1).sum())
        # (3) decode path: previous state (d0, phase t-1) + queue (d0) -> O' = a (x - bk (k.x)) + r0 v0, vs X
        prev, _, _, _ = _dec_codes(L, d0, rows, h, [t - 1 for t in tl_], sd_, j)
        REP = Hh // Hk; kf = kc.view(m, Hk, SF.KD).float()
        if l2: kf = kf * (1.0 / torch.sqrt((kf * kf).sum(-1, keepdim=True) + 1e-6))
        a = gc.view(m, Hh).float().exp(); be = bc.view(m, Hh).float(); ia_ = ia
        kh = kf[ia_, h // REP]; ah = a[ia_, h][:, None, None]; bh = be[ia_, h][:, None, None]
        t_ = (kh[:, :, None] * prev).sum(1)
        Om = ah * (prev - bh * kh[:, :, None] * t_[:, None, :])
        M = SF.M_PW
        qp = torch.stack([d0['qp'].view(-1, SF.KD)[(rr * M) * Hh + h] for rr in rows]).view(torch.float8_e4m3fn).float()
        qps = torch.stack([d0['qps'].view(-1)[(rr * M) * Hh + h] for rr in rows]).float()
        qv = torch.stack([d0['qv'].view(-1, SF.VD)[(rr * M) * Hh + h] for rr in rows]).view(torch.float8_e4m3fn).float()
        qvs = torch.stack([d0['qvs'].view(-1)[(rr * M) * Hh + h] for rr in rows]).float()
        P0 = qp * qps[:, None]; V0 = qv * qvs[:, None]
        Ap = ah[:, :, 0] * (P0 - bh[:, :, 0] * kh * (kh * P0).sum(-1, keepdim=True))
        R0 = RF.enc8(Ap)[0]
        Om = Om + R0[:, :, None] * V0[:, None, :]
        dif = (Om - Xh).abs(); sc = Xh.abs().amax((1, 2), keepdim=True).clamp_min(1e-30)
        O['step_values'] += dif.numel(); O['step_nonzero'] += int((dif > 0).sum()); big = (dif / sc) > 1e-4
        O['step_big'] += int(big.sum()); O['step_big_heads'] = O.get('step_big_heads', 0) + int(big.flatten(1).any(-1).sum()); O['step_max_rel'] = max(O['step_max_rel'], float((dif / sc).max()))
    O['rows'] += len(rows)
