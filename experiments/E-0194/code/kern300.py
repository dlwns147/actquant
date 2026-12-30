"""kern300.py (step 300): the two kernels of the FILL write rule (meas299b.py, class Plan with q = 1) for state heads whose widths go down during a run.
 _f1   every write of a live head: read = q' of the EXACT recurrence of (stored matrix + the pending writes + this write), walked backwards over the slots; the codes are only read. A head with fewer than 8 pending
       writes keeps this one (v FP8, gates, k BF16) and is done. With 8 pending (the 9th write) it builds T = the recurrence itself over the decoded blocks, puts it in TB, fits the scales to T (as kern183's _k1 does for its own matrix)
       and keeps the old scales in the scratch for _f2
 _f2   heads that fold only: kern207's _b2 (text taken from it: same fit, dither, nearest level, RSR, counters) with x = TB in place of its own one-write target, the write correction a = b = c = 0, and a dither phase of
       the head's own: decode at PH, encode at PH + 1 (one step a FOLD, not a token)
 slots the ring holds the bytes the ledger charges for the queue, 264 B a slot and value head (bytes187.py, layout Q): 8 slots a layer; k in BF16 ONCE a key head (a pair of value heads), v in FP8 with an FP16 scale,
       gate g FP32, beta BF16 (the inputs' own types). Ring row = the row's write count TT % 8. A head's pending writes are the last FN of them, so a head that folds on its own (width step) needs nothing moved
 _key  the ninth write of a head reads the slot the write in hand goes into. Its v / g / beta slot is the head's own, but the k slot is shared with the other head of the pair, whose program (maybe of another store,
       launched later) still has to read the key 8 writes back: _f1 only marks PUSH, and _key puts k into the ring after the LAST store's launches of the layer (ks = 0)
 FN [rows, H] uint8 pending writes 0 .. 8: the one thing stored beside the slots and the codes (not in the slot bytes)
 PH [rows, H] dither phase of a head's codes, switch fill300.PHASE. 'fold' (default; PH >= -1, -1 = TT - 1, what the deployed rule and the join leave): the kept counter goes up by one a fold (4 B a head, charged).
       'write' (PH = -2, never stored): the write number of the last fold or width step, TT - 1 - FN, nothing to keep; raises KL by 18 % with all heads at 2 bit
 PUSH (mark from _f1 to _key) and TB (the fold's target) are scratch of one step; FC [rows, H] folds so far is a diagnostic
Heads of a 'each' row never come here: their gate is -1 (fill300.py), and theirs in kern207's launches for the rows of this file"""
import os as _os, hashlib as _hl, tempfile as _tf
import torch
import kern207 as K7

_src = K7.SRC


def _cut(a, b):
    i = _src.index(a); j = _src.index(b)
    assert _src.count(a) == 1 and _src.count(b) == 1 and i < j, ('kern207.py has changed', a[:60], b[:60])
    return _src[i:j]


_head = _src[:_src.index('@triton.jit')]
_fitgate = _cut('@triton.jit\ndef _fit(', '@triton.jit\ndef _b1(')
_near = _cut('@triton.jit\ndef _near(', '@triton.jit\ndef _b2(')
_b2 = _cut('@triton.jit\ndef _b2(', '@triton.jit\ndef _bf(')
for _a, _b, _n in (
    ('LY, KQ,', 'LY, KQ, TB, PH, FN, FC,', 3),
    ('te = tl.load(TT + r).to(tl.uint32); tp = te - 1;',      # a fold. 'fold' phase: kept phase -> + 1; 'write' phase: the codes are 9 writes old (TT - 1 - 8), the new ones get TT
     'ph_ = tl.load(PH + pid); tn_ = tl.load(TT + r).to(tl.int32); te = tl.where(ph_ >= 0, ph_ + 1, tn_).to(tl.uint32); tp = tl.where(ph_ >= 0, ph_, tn_ - 9).to(tl.uint32);', 1),
    ('    co_ = CO + (tl.load(KQ + pid) * H + h) * 3; ah = tl.load(co_); bh = tl.load(co_ + 1); ch = tl.load(co_ + 2);', '    ah = 0.0; bh = 0.0; ch = 0.0;', 1),
    ('        x = a * (m - tl.load(sb + 5 * 128 + kk)[:, None] * tl.load(sb + cc_)[None, :])\n        x = x + tl.load(sb + 4 * 128 + kk)[:, None] * tl.load(sb + 128 + cc_)[None, :]\n',
     '        x = tl.load(TB + pid.to(tl.int64) * K * V + kk[:, None] * V + cc_[None, :])\n', 1),
    ('        xt = a * (m - tl.load(sb + 5 * 128 + j) * t1)\n        xt = xt + tl.load(sb + 4 * 128 + j) * v0\n', '        xt = tl.load(TB + pid.to(tl.int64) * K * V + j * V + vv)\n', 1),
    ('tl.store(st + 2, a2 + tl.sum(s1, 0), mask=act)\n', 'tl.store(st + 2, a2 + tl.sum(s1, 0), mask=act)\n    tl.store(PH + pid, tl.where(ph_ >= 0, ph_ + 1, ph_)); tl.store(FC + pid, tl.load(FC + pid) + 1)\n', 1),
    ('    if md >= 1:\n        _b2(', '    if (md >= 1) & (tl.load(FN + pid) == 0):\n        _b2(', 1)):      # after _f1 a live head has 0 pending exactly when it folds in this step
    assert _b2.count(_a) == _n, ('kern207.py has changed', _b2.count(_a), _a); _b2 = _b2.replace(_a, _b)

_F1 = '''@triton.jit
def _g1(Qp, Kp, Vp, Gp, Bp, O, META, CODES, C32, AUX, NB, NA, S, Y, FX, FM, FA, Wt, CS, md, r, h, pid, TT, scale, LY, FK, FV, FVS, FG, FB, FN, PUSH, PH, TB,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, L2: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr, DM: tl.constexpr, LX: tl.constexpr, YF: tl.constexpr):
    CB: tl.constexpr = 32
    NR: tl.constexpr = M
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K); vall = tl.arange(0, V)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; sb = S + pid.to(tl.int64) * (11 * 128)
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); kin = tl.load(Kp + hk * K + kk); k = kin.to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    gin = tl.load(Gp + pid).to(tl.float32); a = tl.exp(gin); beta = tl.load(Bp + pid).to(tl.float32)
    v = tl.load(Vp + pid * V + vall).to(tl.float32)
    tn = tl.load(TT + r).to(tl.int32)
    n = tl.load(FN + pid).to(tl.int32); fold = n >= M
    ph0 = tl.load(PH + pid); ph = tl.where(ph0 >= 0, ph0, tn - 1 - tl.where(ph0 == -2, n, 0))      # the phase of the stored codes: see the top
    tp = ph.to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    # read: q' of the recurrence, newest write first
    c = beta * tl.sum(q * k, 0); acc = c * v; u = a * (q - c * k)
    for j in range(1, n + 1):
        s = r * NR + (tn + NR - j) % NR; pj = s * H + h
        kj = tl.load(FK + (s * HK + h // REP) * K + kk).to(tl.float32)
        if L2:
            kj = kj * (1.0 / tl.sqrt(tl.sum(kj * kj, 0) + 1e-6))
        aj = tl.exp(tl.load(FG + pj)); bj = tl.load(FB + pj).to(tl.float32)
        vj = tl.load(FV + pj * V + vall).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(FVS + pj).to(tl.float32)
        cj = bj * tl.sum(u * kj, 0); acc = acc + cj * vj; u = aj * (u - cj * kj)
    tl.store(sb + vall, acc, mask=vall < V)
    w = tl.load(Wt + h * K + kk)
    if fold:      # the old scales, for _f2's decode: the fits below write the new ones over them
        if BC == 2:
            g4 = tl.arange(0, 4 * K)
            tl.store(sb + 6 * 128 + g4, tl.load(AUX + abase + g4).to(tl.float32), mask=g4 < 4 * K)
            tl.store(sb + 3 * 128 + vall, tl.load(AUX + abase + K * V // 32 + vall).to(tl.float32), mask=vall < V)
        else:
            tl.store(sb + 6 * 128 + kk, tl.load(AUX + abase + kk).to(tl.float32), mask=kk < K)
            tl.store(sb + 3 * 128 + vall, tl.load(AUX + abase + K + vall).to(tl.float32), mask=vall < V)
    tl.debug_barrier()
    rs = tl.zeros([K], tl.float32)
    for cb in range(0, V // CB):
        cc_ = cb * CB + tl.arange(0, CB)
        code = _unpack(CODES, C32, cbase, kk, cc_, cb, K, V, CB, BC, WP)
        ccv = tl.load(AUX + abase + (K * V // 32 if BC == 2 else K) + cc_).to(tl.float32)
        if BC == 2:
            rr = tl.load(AUX + abase + kk[:, None] * (V // 32) + (cc_ // 32)[None, :]).to(tl.float32)
        else:
            rr = tl.load(AUX + abase + kk).to(tl.float32)[:, None]
        if BC == 2 and DM:
            key = ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32); d0_ = _dith(DM, tp, 0, key)
        else:
            d0_ = 0.0
        zo = code * 2 - 3 if BC == 2 else code - ((1 << (BC - 1)) - 1)
        x = _lev(rr * ccv[None, :], zo, d0_, BC, DM)
        if YF:
            tl.store(Y + pid.to(tl.int64) * K * V + kk[:, None] * V + cc_[None, :], x)
        o = tl.load(sb + cc_) + tl.sum(u[:, None] * x, 0)
        tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
        if fold:
            X = x
            for i in range(0, M):      # oldest first: the write i + 1 .. M back
                s = r * NR + (tn + NR - M + i) % NR; pj = s * H + h
                kj = tl.load(FK + (s * HK + h // REP) * K + kk).to(tl.float32)
                if L2:
                    kj = kj * (1.0 / tl.sqrt(tl.sum(kj * kj, 0) + 1e-6))
                aj = tl.exp(tl.load(FG + pj)); bj = tl.load(FB + pj).to(tl.float32)
                vj = tl.load(FV + pj * V + cc_).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(FVS + pj).to(tl.float32)
                t = tl.sum(kj[:, None] * X, 0)
                X = aj * (X - (bj * kj)[:, None] * t[None, :]) + (bj * kj)[:, None] * vj[None, :]
            t = tl.sum(k[:, None] * X, 0)
            vc_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
            X = a * (X - (beta * k)[:, None] * t[None, :]) + (beta * k)[:, None] * vc_[None, :]
            tl.store(TB + pid.to(tl.int64) * K * V + kk[:, None] * V + cc_[None, :], X)
            if BC == 2:
                mg = tl.sum(tl.abs(X), 1) * (1.0 / 32)
                rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w)))
                cs_ = _fit(X, w, rg[:, None], K, BC)
                tl.store(AUX + abase + kk * (V // 32) + cb, rg.to(tl.float16))
                tl.store(AUX + abase + K * V // 32 + cc_, cs_.to(tl.float16))
            else:
                rs = rs + tl.sum(tl.abs(X), 1)
    if BC != 2:
        if fold:
            tl.debug_barrier()
            rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
            for cb in range(0, V // CB):
                cc_ = cb * CB + tl.arange(0, CB)
                x2 = tl.load(TB + pid.to(tl.int64) * K * V + kk[:, None] * V + cc_[None, :])
                cs_ = _fit(x2, w, rfv[:, None], K, BC)
                tl.store(AUX + abase + K + cc_, cs_.to(tl.float16))
            tl.debug_barrier()
            tl.store(AUX + abase + kk, rfv.to(tl.float16), mask=kk < K)
    # this write into the ring (also at a fold, where nobody will read it): the slot's bytes as the ledger charges them; k follows in _key
    s = r * NR + tn % NR; pp = s * H + h
    am = tl.max(tl.abs(v), 0); vs = _half(tl.div_rn(am, 448.0)); vc = tl.minimum(tl.maximum(tl.div_rn(v, vs), -448.0), 448.0).to(tl.float8e4nv); vs = tl.where(am > 0, vs, 0.0)
    tl.store(FV + pp * V + vall, vc.to(tl.uint8, bitcast=True), mask=vall < V); tl.store(FVS + pp, vs.to(tl.float16))
    tl.store(FG + pp, gin); tl.store(FB + pp, beta.to(tl.bfloat16))
    if h % REP == 0:
        tl.store(PUSH + pid, tn + 1)
    tl.store(FN + pid, tl.where(fold, 0, n + 1).to(tl.uint8)); tl.store(PH + pid, tl.where(ph0 == -2, ph0, ph))
    act = md >= 2
    cs = CS + pid * 5
    tl.store(cs, tl.load(cs) + tl.where(act & (n < M), 1.0, 0.0))      # a fold's write is counted by _f2
    if LX:      # the loss of a write is 0 in these drivers; its writes are still counted
        tl.store(FA + pid, tl.load(FA + pid) + tl.where(act, tl.load(FM + r), 0.0))


@triton.jit
def _f1(Qp, Kp, Vp, Gp, Bp, O, META, CODES, C32, AUX, NB, NA, S, Y, FX, FM, FA, HL, Wt, CS, MODE, AT, KS, NC, TT, scale, LY, FK, FV, FVS, FG, FB, FN, PUSH, PH, TB,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, L2: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr, DM: tl.constexpr, LX: tl.constexpr, YF: tl.constexpr, GH: tl.constexpr):
    i = tl.program_id(0); r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h
    md = _gate(MODE, AT, KS, r, pid, GH)
    if md >= 1:
        _g1(Qp, Kp, Vp, Gp, Bp, O, META, CODES, C32, AUX, NB, NA, S, Y, FX, FM, FA, Wt, CS, md, r, h, pid, TT, scale, LY, FK, FV, FVS, FG, FB, FN, PUSH, PH, TB, H, HK, REP, K, V, M, L2, BC, WP, DM, LX, YF)


@triton.jit
def _key(Kp, FK, PUSH, H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, NR: tl.constexpr):
    i = tl.program_id(0); r = i // HK; hk = i % HK; pid = r * H + hk * REP
    t = tl.load(PUSH + pid)
    if t > 0:
        kk = tl.arange(0, K)
        tl.store(FK + ((r * NR + (t - 1) % NR) * HK + hk) * K + kk, tl.load(Kp + i * K + kk).to(tl.bfloat16))
        tl.store(PUSH + pid, 0)


'''
_q = _head + _fitgate + _near + _F1 + _b2
SRC = _q
_p = _os.path.join(_os.environ.get('KERN300_DIR') or _os.path.join(_tf.gettempdir(), f'kern300_{_os.getuid()}'), _hl.sha256(_q.encode()).hexdigest()[:16] + '.py')
if not _os.path.exists(_p):
    _os.makedirs(_os.path.dirname(_p), exist_ok=True); open(f'{_p}.{_os.getpid()}', 'w').write(_q); _os.replace(f'{_p}.{_os.getpid()}', _p)      # triton reads a kernel's source by file and line
exec(compile(_q, _p, 'exec'), globals())


def launches(L, d, inp, o, S, Y, mode, at, ks, tt, ly, co, cs, kap, tau, ut, st, lam, dm, per, l2, Hk, M, last, kq, F, only=None, loss=None, K=128, V=128):
    """as kern207.launches for the rows of rule FILL; at must be the gate table that holds -1 for the other rows. F: the ring and counters of layer ly (fill300.py) -> [(kernel, grid, args, kwargs)]"""
    q, k, v, g, b = inp; m = mode.shape[0]; H = L.H; REP = H // Hk
    assert k.dtype == torch.bfloat16 and b.dtype == torch.bfloat16 and g.dtype == torch.float32, ('the slot formats are the input formats of k, beta, g', k.dtype, b.dtype, g.dtype)
    gh = K7.gate(mode, at, m, H); assert gh == 2 and M == 8 and dm in (0, 1) and K == V == 128 and H % Hk == 0 and S.shape == (m, H, 11, 128)
    assert cs.shape == (m, H, 5) and ut.shape == (2, H, K, 9) and st.shape == (m, H, 3) and F['fk'].numel() >= m * 8 * Hk * K and F['fn'].shape == (m, H) and F['fn'].dtype == torch.uint8 and F['tb'].shape == (m, H, K, V)
    c32 = d['codes'].view(torch.int32); r = []; X = loss or (None, None, None)
    if S.device not in K7.ZERO: K7.ZERO[S.device] = torch.full((32,), -0.0, device=S.device)
    for c, hl in L.xcls:
        if only is not None: hl = K7.lists(hl, only)
        if not hl.numel(): continue
        z = per[c]; assert z.get('fq') and not any(z.get(n) for n in ('fd', 'dx', 'rc', 'sp')), ('kern300 has the text of fq = 1, fd = dx = rc = sp = 0', c, z); D = dm if c == 2 else 0; n = hl.numel()
        C = dict(H=H, HK=Hk, REP=REP, K=K, V=V, L2=bool(l2), BC=c, DM=D, GH=gh, YF=int(last), enable_fp_fusion=False)
        r.append((_f1, (m * n,), (q, k, v, g, b, o, L.meta, d['codes'], c32, d['aux'], L.NB, L.NA, S, Y, *X, hl, L.w, cs, mode, at, int(ks), n, tt, K ** -0.5, int(ly), F['fk'], F['fv'], F['fvs'], F['fg'], F['fb'], F['fn'], F['push'], F['ph'], F['tb']),
                  dict(C, LX=int(bool(loss)), M=M, WP=z.get('wp', 0), num_warps=max(4, z['nw']))))
        r.append((_k2, (m * n,), (d['codes'], c32, d['aux'], S, K7.ZERO[S.device], Y, k, g, b, co, cs, L.meta, hl, mode, at, int(ks), n, tt, ut, st, L.NB, L.NA, float(kap), float(tau), float(lam), int(ly), kq, F['tb'], F['ph'], F['fn'], F['fc']),
                  dict(C, num_warps=4)))
    if int(ks) == 0: r.append((_key, (m * Hk,), (k, F['fk'], F['push']), dict(H=H, HK=Hk, REP=REP, K=K, NR=M, num_warps=4)))      # the last store of the layer (fuse207 direct): every _f1 has read
    return r
