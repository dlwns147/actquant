"""kern276.py (step 276b): kern183.py's text and gdn126s._dec's with ONE change: the 128 column scales of a head have an address of their own, acol = r * NA + META[h, 3] (state276.lay6), in place of abase, the address of the row scales.
Every load and store keeps its shape and its constant (.. + K * V // 32 + cc, .. + K + cc), so META[h, 3] = place of the first column scale - 512 (2 bit) | - 128 (other widths). With META[h, 3] = META[h, 2] the kernels are kern183's
Why: a 2-bit head has 512 row scales = 1,024 B = one page of the pool, and its 256 B of column scales stay where they were at 8, 6, 4, 3 bit. Written by a script from the two files; same() makes the text anew and compares, at every start"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from gdn98k import _fp8, _half
from gdn98x import _codes_c
from gdn126s import _dith, _pack, _unpack


@triton.jit
def _dec(CODES, C32, AUX, cbase, abase, acol, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr, DM: tl.constexpr = 0, tp=0, seedv=0, kbase=0):
    """gdn98x._dec_c (BC != 0, DEC = 1) with the unpack above (same values)."""
    if BC == 16:
        x = tl.load(AUX + abase + kk[:, None] * V + cc_[None, :]).to(tl.float32)
    else:
        code = _unpack(CODES, C32, cbase, kk, cc_, cb, K, V, CB, BC, WP)
        if BC == 2:
            z = code * 2 - 3
            rr = tl.load(AUX + abase + kk[:, None] * (V // 32) + (cc_ // 32)[None, :]).to(tl.float32)
            ccv = tl.load(AUX + acol + K * V // 32 + cc_).to(tl.float32)
            if DM and (DM < 5 or DM == 7):      # E-0180: DM 7 subtracts; E-0170: subtractive dither of the previous encode (E-0175: DM 5 / 6 decode plainly, x = s z) (count tp): x = s clamp(z - 2 d, -3, 3)
                key = ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32)
                dd = _dith(DM, tp, seedv, key)
                x = (rr * ccv[None, :]) * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0)
            else:
                x = (rr * ccv[None, :]) * z
        else:
            z = code - ((1 << (BC - 1)) - 1)
            rf = tl.load(AUX + abase + kk).to(tl.float32)
            ccv = tl.load(AUX + acol + K + cc_).to(tl.float32)
            x = (rf[:, None] * ccv[None, :]) * z
    return x


@triton.jit
def _fit(x, w, rr, K: tl.constexpr, BC: tl.constexpr):
    """_enc's scales: -> c"""
    qmax: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    ww = (w * w)[:, None]
    y0 = tl.div_rn(x, rr)
    c0 = _half(tl.div_rn(tl.max(tl.abs(y0), 0), qmax))
    z = _codes_c(tl.div_rn(y0, c0[None, :]), BC, qmax)
    vq = rr * z
    num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
    return _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))


@triton.jit
def _gate(MODE, AT, KS, r, pid, GH: tl.constexpr):
    if GH == 0:
        md = tl.load(MODE + pid)
    else:
        md = tl.load(MODE + r)
        if GH == 2:
            md = tl.where(tl.load(AT + pid).to(tl.int32) == KS, md, -1)
    return md


@triton.jit
def _b1(Qp, Kp, Vp, Gp, Bp, O, META, CODES, C32, AUX, NB, NA, QP, QPS, QV, QVS, S, Z, FX, FM, FA, HL, Wt, md, r, h, pid, TT, scale, LY,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, L2: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr, DM: tl.constexpr, LX: tl.constexpr):
    CB: tl.constexpr = 32
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + ao; acol = r.to(tl.int64) * NA + tl.load(META + h * 4 + 3); cbase = r.to(tl.int64) * NB + co; sb = S + pid.to(tl.int64) * (11 * 128)
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    bk = beta * k
    tp = tl.load(TT + r).to(tl.uint32) - 1; kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    live = md >= 1
    NBK = tl.where(live, V // CB, 0)
    jj = tl.arange(0, M); qr = (r * M + jj) * H + h
    P = tl.load(QP + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
    Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
    Rc, Rs = _fp8(Ap, 1)
    Rv = Rc.to(tl.float32) * Rs[:, None]
    cj = tl.sum((Rv - Ap) * q[None, :], 1)
    r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
    pk = tl.sum(k[None, :] * P, 1); pq = tl.sum(q[None, :] * P, 1); kq = tl.sum(k * q, 0)
    w = tl.load(Wt + h * K + kk)
    vall = tl.arange(0, V)
    tl.store(sb + 4 * 128 + kk, r0, mask=live & (kk < K)); tl.store(sb + 5 * 128 + kk, bk, mask=live & (kk < K))
    if LX:      # the extra loss of a write (joint161.py xl_layer): the stored column scales times 1 + x, before the decode; the count of writes under it
        u = tl.where(md >= 2, tl.load(FM + r), 0.0); ca = AUX + acol + (K * V // 32 if BC == 2 else K) + vall
        tl.store(ca, (tl.load(ca).to(tl.float32) * (1.0 + tl.load(FX + pid) * u)).to(tl.float16), mask=live & (vall < V)); tl.store(FA + pid, tl.load(FA + pid) + u)
        tl.debug_barrier()
    if BC == 2:
        g4 = tl.arange(0, 4 * K)
        tl.store(sb + 6 * 128 + g4, tl.load(AUX + abase + g4).to(tl.float32), mask=live & (g4 < 4 * K))
        tl.store(sb + 3 * 128 + vall, tl.load(AUX + acol + K * V // 32 + vall).to(tl.float32), mask=live & (vall < V))
    else:
        tl.store(sb + 6 * 128 + kk, tl.load(AUX + abase + kk).to(tl.float32), mask=live & (kk < K))
        tl.store(sb + 3 * 128 + vall, tl.load(AUX + acol + K + vall).to(tl.float32), mask=live & (vall < V))
        rs = tl.zeros([K], tl.float32)
    tl.debug_barrier()
    for cb in range(0, NBK):
        cc_ = cb * CB + tl.arange(0, CB)
        x = _dec(CODES, C32, AUX, cbase, abase, acol, kk, cc_, cb, K, V, CB, BC, WP, DM, tp, tp, kbase)
        v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
        Vb = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None]
        t = tl.sum(k[:, None] * x, 0)
        kv = a * (t + tl.sum(pk[:, None] * Vb, 0))
        delta = (v_ - kv) * beta
        o = a * (tl.sum(q[:, None] * x, 0) + tl.sum(pq[:, None] * Vb, 0)) + delta * kq
        dl = tl.sum(cj[:, None] * Vb, 0)
        o = o.to(tl.bfloat16).to(tl.float32) + dl
        om = a * (x - bk[:, None] * t[None, :])
        v0 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0)
        om = om + r0[:, None] * v0[None, :]
        tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
        tl.store(sb + cc_, t); tl.store(sb + 128 + cc_, v0)
        if BC == 2:
            ax = tl.abs(om)
            mg = tl.sum(ax, 1) * (1.0 / 32)
            rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w)))
            c = _fit(om, w, rg[:, None], K, BC)
            tl.store(AUX + abase + kk * (V // 32) + cb, rg.to(tl.float16))
            tl.store(AUX + acol + K * V // 32 + cc_, c.to(tl.float16))
        else:
            rs = rs + tl.sum(tl.abs(om), 1)
    if BC != 2:
        tl.debug_barrier()
        rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
        for cb in range(0, NBK):
            cc_ = cb * CB + tl.arange(0, CB)
            x2 = _dec(CODES, C32, AUX, cbase, abase, acol, kk, cc_, cb, K, V, CB, BC, WP)
            x2 = x2 + tl.load(Z + kk[:, None] * 0 + tl.arange(0, 32)[None, :])
            om2 = a * (x2 - tl.load(sb + 5 * 128 + kk)[:, None] * tl.load(sb + cc_)[None, :])
            om2 = om2 + tl.load(sb + 4 * 128 + kk)[:, None] * tl.load(sb + 128 + cc_)[None, :]
            c = _fit(om2, w, rfv[:, None], K, BC)
            tl.store(AUX + acol + K + cc_, c.to(tl.float16))
        tl.debug_barrier()
        tl.store(AUX + abase + kk, rfv.to(tl.float16), mask=live & (kk < K))
    Vc = tl.load(QV + qr[:, None] * V + vall[None, :]); Vs = tl.load(QVS + qr)
    pc, ps = _fp8(beta * k, 0)
    vc, vs = _fp8(tl.load(Vp + pid * V + vall).to(tl.float32), 0)
    tl.debug_barrier()
    sm = (jj >= 1)
    qs = (r * M + jj - 1) * H + h
    tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
    tl.store(QPS + qs, Rs, mask=sm)
    tl.store(QV + qs[:, None] * V + vall[None, :], Vc, mask=sm[:, None] & (vall[None, :] < V))
    tl.store(QVS + qs, Vs, mask=sm)
    ql = (r * M + M - 1) * H + h
    tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps * 1.0)
    tl.store(QV + ql * V + vall, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs * 1.0)


@triton.jit
def _k1(Qp, Kp, Vp, Gp, Bp, O, META, CODES, C32, AUX, NB, NA, QP, QPS, QV, QVS, S, Z, FX, FM, FA, HL, Wt, MODE, AT, KS, NC, TT, scale, LY,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, L2: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr, DM: tl.constexpr, LX: tl.constexpr, GH: tl.constexpr):
    i = tl.program_id(0); r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h
    md = _gate(MODE, AT, KS, r, pid, GH)
    if md != -1:
        _b1(Qp, Kp, Vp, Gp, Bp, O, META, CODES, C32, AUX, NB, NA, QP, QPS, QV, QVS, S, Z, FX, FM, FA, HL, Wt, md, r, h, pid, TT, scale, LY, H, HK, REP, K, V, M, L2, BC, WP, DM, LX)


@triton.jit
def _near(y, sp, rr, c, dd, BC: tl.constexpr, DM: tl.constexpr):
    """nearest level of y on the stored scales: the deployed rule (_enc) and _comp's (_block), the same formula"""
    if BC == 2 and DM:
        yy = tl.where(sp != 0, tl.div_rn(y, sp), 0.0)
        z = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)
    else:
        qm: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
        yy = tl.div_rn(tl.div_rn(y, rr), c)
        if BC == 2:
            z = tl.where(yy >= 0, 1.0, -1.0) * tl.where(tl.abs(yy) >= 2, 3.0, 1.0)
        else:
            z = tl.minimum(tl.maximum(libdevice.rint(yy), -qm), qm)
    return z


@triton.jit
def _lev(sp, z, dd, BC: tl.constexpr, DM: tl.constexpr):
    if BC == 2 and DM:
        return sp * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0)
    else:
        return sp * z


@triton.jit
def _b2(CODES, C32, AUX, S, Z, Y, Kp, Gp, Bp, CO, CS, META, HL, md, r, h, pid, TT, UT, ST, NB, NA, KAP, TAU, LAM, LY,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr, L2: tl.constexpr, YF: tl.constexpr):
    qm: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    du: tl.constexpr = 2.0 if BC == 2 else 1.0
    lim: tl.constexpr = 2 if BC == 2 else 1
    kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + tl.load(META + h * 4 + 2); acol = r.to(tl.int64) * NA + tl.load(META + h * 4 + 3); cbase = r.to(tl.int64) * NB + tl.load(META + h * 4 + 1); sb = S + pid.to(tl.int64) * (11 * 128)
    te = tl.load(TT + r).to(tl.uint32); tp = te - 1; kbase = ((LY * 64 + h) * 128).to(tl.uint32); live = md >= 1; act = md >= 2; NBK = tl.where(live, V // 32, 0)
    k = tl.load(Kp + (r * HK + h // REP) * K + kk).to(tl.float32)
    if L2:
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); bk = tl.load(Bp + pid).to(tl.float32) * k
    tl.store(sb + 10 * 128 + kk, bk, mask=live & (kk < K))
    ah = tl.load(CO + h * 3); bh = tl.load(CO + h * 3 + 1); ch = tl.load(CO + h * 3 + 2); lm = lim * KAP
    num = tl.zeros([K], tl.float32); den = tl.zeros([K], tl.float32); chg = tl.zeros([K], tl.float32); c2 = tl.zeros([K], tl.float32); ps = tl.zeros([K], tl.float32)
    for cb in range(0, NBK):
        cc_ = cb * 32 + tl.arange(0, 32)
        code = _unpack(CODES, C32, cbase, kk, cc_, cb, K, V, 32, BC, 1)
        cold = tl.load(sb + 3 * 128 + cc_); c = tl.load(AUX + acol + (K * V // 32 if BC == 2 else K) + cc_).to(tl.float32)
        if BC == 2:
            rold = tl.load(sb + 6 * 128 + kk[:, None] * 4 + (cc_ // 32)[None, :]); rr = tl.load(AUX + abase + kk[:, None] * (V // 32) + (cc_ // 32)[None, :]).to(tl.float32)
        else:
            rold = tl.load(sb + 6 * 128 + kk)[:, None]; rr = tl.load(AUX + abase + kk).to(tl.float32)[:, None]
        if BC == 2 and DM:
            key = ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32); d0_ = _dith(DM, tp, 0, key); dd = _dith(DM, te, 0, key)
        else:
            d0_ = 0.0; dd = 0.0
        zo = code * 2 - 3 if BC == 2 else code - ((1 << (BC - 1)) - 1)
        m = _lev(rold * cold[None, :], zo, d0_, BC, DM)
        zt = tl.load(Z + kk[:, None] * 0 + tl.arange(0, 32)[None, :])
        if BC != 2:
            m = m + zt
        if YF:
            tl.store(Y + pid.to(tl.int64) * K * V + kk[:, None] * V + cc_[None, :], m)
        x = a * (m - tl.load(sb + 5 * 128 + kk)[:, None] * tl.load(sb + cc_)[None, :])
        x = x + tl.load(sb + 4 * 128 + kk)[:, None] * tl.load(sb + 128 + cc_)[None, :]
        km = k[:, None] * m; xx = x * x
        if BC == 2:
            km = km + zt; xx = xx + zt
        t = tl.sum(km, 0)
        tl.store(sb + 2 * 128 + cc_, t)
        if BC == 2:      # t read back: else its layout (rows [4] x [4], as in _comp) spreads to the sums that _comp made over [32] x [4]
            tl.debug_barrier()
            t = tl.load(sb + 2 * 128 + cc_)
        am = a * (m - bk[:, None] * t[None, :])
        sp = rr * c[None, :]
        cap = lm * tl.abs(sp)
        xn = x + tl.minimum(tl.maximum(ah * m + bh * (am - m) + ch * (x - am), -cap), cap)
        z0 = _near(x, sp, rr, c[None, :], dd, BC, DM); z1 = _near(xn, sp, rr, c[None, :], dd, BC, DM)
        d0 = _lev(sp, z0, dd, BC, DM); d1 = _lev(sp, z1, dd, BC, DM)
        num += tl.sum(d1 * x, 1); den += tl.sum(xx, 1); chg += tl.sum(tl.where(z1 != z0, 1.0, 0.0), 1); c2 += tl.sum((xn - x) * (xn - x), 1); ps += tl.sum((d1 - d0) * (xn - x), 1)
    hit = tl.sum(num, 0) > (1.0 + TAU) * tl.sum(den, 0)
    f = tl.where(hit | (md == 1), 0.0, 1.0)
    cs = CS + pid * 5
    tl.store(cs, tl.load(cs) + tl.where(act, 1.0, 0.0)); tl.store(cs + 1, tl.load(cs + 1) + tl.where(act & hit, 1.0, 0.0)); tl.store(cs + 2, tl.load(cs + 2) + f * tl.sum(chg, 0) * (1.0 / (K * V)))
    tl.store(cs + 3, tl.load(cs + 3) + f * tl.sum(c2, 0)); tl.store(cs + 4, tl.load(cs + 4) + f * tl.sum(ps, 0))
    tl.debug_barrier()
    vv = tl.arange(0, V); ub = (tl.where(act, md - 2, 0) * H + h) * K * 9; NJ = tl.where(live, K, 0)
    c = tl.load(AUX + acol + (K * V // 32 if BC == 2 else K) + vv).to(tl.float32)
    cold = tl.load(sb + 3 * 128 + vv); t1 = tl.load(sb + vv); v0 = tl.load(sb + 128 + vv); t2 = tl.load(sb + 2 * 128 + vv)
    y0 = tl.zeros([V], tl.float32); y1 = tl.zeros([V], tl.float32); y2 = tl.zeros([V], tl.float32); y3 = tl.zeros([V], tl.float32)
    y4 = tl.zeros([V], tl.float32); y5 = tl.zeros([V], tl.float32); y6 = tl.zeros([V], tl.float32); y7 = tl.zeros([V], tl.float32)
    nf = tl.zeros([V], tl.float32); s0 = tl.zeros([V], tl.float32); s1 = tl.zeros([V], tl.float32)
    for j in range(0, NJ):
        kj = tl.arange(0, 1) + j
        code = tl.reshape(_unpack(CODES, C32, cbase, kj, vv, 0, 1, V, V, BC, 1), [V])
        if BC == 2:
            rold = tl.load(sb + 6 * 128 + j * 4 + vv // 32); rr = tl.load(AUX + abase + j * (V // 32) + vv // 32).to(tl.float32)
        else:
            rold = tl.load(sb + 6 * 128 + j); rr = tl.load(AUX + abase + j).to(tl.float32)
        if BC == 2 and DM:
            key = ((kbase + j) * 128 + vv).to(tl.uint32); d0_ = _dith(DM, tp, 0, key); dd = _dith(DM, te, 0, key)
        else:
            d0_ = 0.0; dd = 0.0
        zo = code * 2 - 3 if BC == 2 else code - ((1 << (BC - 1)) - 1)
        m = _lev(rold * cold, zo, d0_, BC, DM)
        xt = a * (m - tl.load(sb + 5 * 128 + j) * t1)
        xt = xt + tl.load(sb + 4 * 128 + j) * v0
        am = a * (m - tl.load(sb + 10 * 128 + j) * t2)
        sp = rr * c
        cap = lm * tl.abs(sp)
        x = xt + f * tl.minimum(tl.maximum(ah * m + bh * (am - m) + ch * (xt - am), -cap), cap)
        z = _near(x, sp, rr, c, dd, BC, DM)
        e0 = _lev(sp, z, dd, BC, DM) - x
        zn = z + du * tl.where((e0 < 0) == (sp > 0), 1.0, -1.0)
        e1 = _lev(sp, zn, dd, BC, DM) - x
        ok = (tl.abs(zn) <= qm) & (sp != 0) & (e0 != 0)
        D = e1 * e1 - e0 * e0; dl = e1 - e0
        b = UT + ub + j * 9
        u0 = tl.load(b); u1 = tl.load(b + 1); u2 = tl.load(b + 2); u3 = tl.load(b + 3); u4 = tl.load(b + 4); u5 = tl.load(b + 5); u6 = tl.load(b + 6); u7 = tl.load(b + 7); un = tl.load(b + 8)
        dot = y0 * u0; dot = dot + y1 * u1; dot = dot + y2 * u2; dot = dot + y3 * u3; dot = dot + y4 * u4; dot = dot + y5 * u5; dot = dot + y6 * u6; dot = dot + y7 * u7
        g = act & ok & ((dot * ((2 * LAM) * dl) + (tl.maximum(D, 0.0) + (LAM * D) * un)) < 0)
        e = tl.where(g, e0 + dl, e0)
        y0 = tl.fma(e, u0, y0); y1 = tl.fma(e, u1, y1); y2 = tl.fma(e, u2, y2); y3 = tl.fma(e, u3, y3)
        y4 = tl.fma(e, u4, y4); y5 = tl.fma(e, u5, y5); y6 = tl.fma(e, u6, y6); y7 = tl.fma(e, u7, y7)
        nf = nf + tl.where(g, 1.0, 0.0); s0 = s0 + e0 * e0; s1 = s1 + e * e
        zz = tl.where(g, zn, z)
        if BC == 2:
            off = ((zz + 3.0) * 0.5).to(tl.int32)
        else:
            off = (zz + qm).to(tl.int32)
        _pack(tl.reshape(off, [1, V]), CODES, C32, cbase, kj, vv, 0, 1, V, V, BC, 1)
    st = ST + pid * 3
    a0 = tl.load(st, mask=act, other=0.0); a1 = tl.load(st + 1, mask=act, other=0.0); a2 = tl.load(st + 2, mask=act, other=0.0)
    tl.store(st, a0 + tl.sum(nf, 0) * (1.0 / (K * V)), mask=act); tl.store(st + 1, a1 + tl.sum(s0, 0), mask=act); tl.store(st + 2, a2 + tl.sum(s1, 0), mask=act)


@triton.jit
def _k2(CODES, C32, AUX, S, Z, Y, Kp, Gp, Bp, CO, CS, META, HL, MODE, AT, KS, NC, TT, UT, ST, NB, NA, KAP, TAU, LAM, LY,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr, L2: tl.constexpr, YF: tl.constexpr, GH: tl.constexpr):
    i = tl.program_id(0); r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h
    md = _gate(MODE, AT, KS, r, pid, GH)
    if md >= 1:
        _b2(CODES, C32, AUX, S, Z, Y, Kp, Gp, Bp, CO, CS, META, HL, md, r, h, pid, TT, UT, ST, NB, NA, KAP, TAU, LAM, LY, H, HK, REP, K, V, BC, DM, L2, YF)


@triton.jit
def _bf(Qp, Kp, Vp, Gp, Bp, O, F32, md, r, h, pid, META, NA, scale, H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, L2: tl.constexpr):
    CB: tl.constexpr = 32
    kk = tl.arange(0, K); abase = r.to(tl.int64) * NA + tl.load(META + h * 4 + 2); a32 = abase // 2; NBK = tl.where(md == 0, V // CB, 0)      # address and loop as in _sts: a constant K * V, or a constant loop, lets Triton load four values at once and sum in another order
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    for cb in range(0, NBK):
        cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
        s = tl.load(F32 + a32 + off2)
        v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
        st = s * a
        kv = tl.sum(st * k[:, None], 0)
        delta = (v_ - kv) * beta
        st = st + k[:, None] * delta[None, :]
        o = tl.sum(st * q[:, None], 0)
        tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
        tl.store(F32 + a32 + off2, st)


@triton.jit
def _f32(Qp, Kp, Vp, Gp, Bp, O, F32, HL, MODE, AT, KS, NC, META, NA, scale, H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, L2: tl.constexpr, GH: tl.constexpr):
    i = tl.program_id(0); r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h
    md = _gate(MODE, AT, KS, r, pid, GH)
    if md == 0:
        _bf(Qp, Kp, Vp, Gp, Bp, O, F32, md, r, h, pid, META, NA, scale, H, HK, REP, K, V, L2)


ZERO = {}; HL = {}; META = {}


def lists(hl, only):
    k = (hl.data_ptr(), hl.numel(), tuple(only), str(hl.device))      # by address: reading hl on the CPU is not allowed while a CUDA graph is captured. Made in the first, eager step; hl is kept, so its address stays its own
    if k not in HL: HL[k] = (hl, torch.tensor([h for h in hl.tolist() if h in set(only)], dtype=hl.dtype, device=hl.device))
    return HL[k][1]


def gate(mode, at, m, H):
    if at is not None: assert mode.shape == (m,) and at.shape == (m, H) and at.is_contiguous() and at.element_size() == 1; gh = 2
    else: assert mode.shape in ((m,), (m, H)); gh = 2 - mode.dim()
    assert mode.dtype == torch.int32 and mode.is_contiguous(); return gh


def launches(L, d, inp, o, S, Y, mode, at, ks, tt, ly, co, cs, kap, tau, ut, st, lam, dm, per, l2, Hk, M, last, only=None, loss=None, K=128, V=128):
    """inp = (q, k, v, g, b) of the layer; gate (mode, at, ks): see the top; only = heads that may ever live in this store -> [(kernel, grid, args, kwargs)]"""
    q, k, v, g, b = inp; m = mode.shape[0]; H = L.H
    gh = gate(mode, at, m, H); assert S.shape == (m, H, 11, 128) and S.dtype == torch.float32 and dm in (0, 1) and K == V == 128
    assert L.NB % 4 == 0 and all(c0 % 4 == 0 for _, c0, _, _, _ in L.heads) and d['codes'].is_contiguous() and all(c in (2, 3, 4, 6, 8) for c, _ in L.xcls), 'coded heads, 4-byte aligned'
    assert co.shape == (H, 3) and co.dtype == torch.float32 and co.is_contiguous() and cs.shape == (m, H, 5) and cs.is_contiguous() and ut.shape == (2, H, K, 9) and ut.is_contiguous() and st.shape == (m, H, 3) and st.is_contiguous() and H % Hk == 0
    c32 = d['codes'].view(torch.int32); r = []; X = loss or (None, None, None)
    if loss: assert all(t.dtype == torch.float32 and t.is_contiguous() for t in X) and X[0].shape == X[2].shape == (m, H) and X[1].shape == (m,)
    if S.device not in ZERO: ZERO[S.device] = torch.full((32,), -0.0, device=S.device)
    for c, hl in L.xcls:
        if only is not None: hl = lists(hl, only)
        if not hl.numel(): continue
        z = per[c]; assert z.get('fq') and not any(z.get(n) for n in ('fd', 'dx', 'rc', 'sp')), ('kern183 has the text of fq = 1, fd = dx = rc = sp = 0', c, z); D = dm if c == 2 else 0; n = hl.numel(); C = dict(H=H, HK=Hk, REP=H // Hk, K=K, V=V, L2=bool(l2), BC=c, DM=D, GH=gh, enable_fp_fusion=False)
        r.append((_k1, (m * n,), (q, k, v, g, b, o, L.meta, d['codes'], c32, d['aux'], L.NB, L.NA, d['qp'], d['qps'], d['qv'], d['qvs'], S, ZERO[S.device], *X, hl, L.w, mode, at, int(ks), n, tt, K ** -0.5, int(ly)), dict(C, LX=int(bool(loss)), M=M, WP=z.get('wp', 0), num_warps=z['nw'])))
        r.append((_k2, (m * n,), (d['codes'], c32, d['aux'], S, ZERO[S.device], Y, k, g, b, co, cs, L.meta, hl, mode, at, int(ks), n, tt, ut, st, L.NB, L.NA, float(kap), float(tau), float(lam), int(ly)), dict(C, YF=int(last), num_warps=4)))
    return r


def f32_launch(f32, inp, o, hl, mode, at, ks, l2, Hk, nw=4, K=128, V=128):
    q, k, v, g, b = inp; m, H = f32.shape[:2]; gh = gate(mode, at, m, H); n = hl.numel(); dv = f32.device
    if (H, dv) not in META: META[H, dv] = torch.tensor([[32, 0, h * K * V * 2, 0] for h in range(H)], dtype=torch.int32, device=dv)      # gdn126.Lay's for a layer of fp32 heads: offsets in FP16 units
    assert f32.shape == (m, H, K, V) and f32.dtype == torch.float32 and f32.is_contiguous()
    return _f32, (m * n,), (q, k, v, g, b, o, f32, hl, mode, at, int(ks), n, META[H, dv], H * K * V * 2, K ** -0.5), dict(H=H, HK=Hk, REP=H // Hk, K=K, V=V, L2=bool(l2), GH=gh, num_warps=nw, enable_fp_fusion=False)


REP = [('    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; sb =', '    abase = r.to(tl.int64) * NA + ao; acol = r.to(tl.int64) * NA + tl.load(META + h * 4 + 3); cbase = r.to(tl.int64) * NB + co; sb =', 1), ('    abase = r.to(tl.int64) * NA + tl.load(META + h * 4 + 2); cbase =', '    abase = r.to(tl.int64) * NA + tl.load(META + h * 4 + 2); acol = r.to(tl.int64) * NA + tl.load(META + h * 4 + 3); cbase =', 1), ('AUX + abase + (K * V // 32 if BC == 2 else K)', 'AUX + acol + (K * V // 32 if BC == 2 else K)', 3), ('AUX + abase + K * V // 32 + ', 'AUX + acol + K * V // 32 + ', 2), ('AUX + abase + K + ', 'AUX + acol + K + ', 2), ('_dec(CODES, C32, AUX, cbase, abase, kk', '_dec(CODES, C32, AUX, cbase, abase, acol, kk', 2), ('from gdn126s import _dec, _dith, _pack, _unpack\n', 'from gdn126s import _dith, _pack, _unpack\n', 1)]
DEC = [('cbase, abase, kk', 'cbase, abase, acol, kk', 1), ('AUX + abase + K * V // 32 + cc_', 'AUX + acol + K * V // 32 + cc_', 1), ('AUX + abase + K + cc_', 'AUX + acol + K + cc_', 1)]


def same():
    """this file = kern183.py + gdn126s._dec with the replacements above, and nothing else"""
    import re, gdn126s, kern183
    def ap(t, R):
        for a, b, n in R: assert t.count(a) == n, ('a source has changed', a); t = t.replace(a, b)
        return t
    s = open(kern183.__file__).read(); g = open(gdn126s.__file__).read(); m = open(__file__).read(); f = '@triton.jit\ndef '
    d = ap(re.split(r'\n\n\n', g[g.index(f + '_dec('):])[0].rstrip(), DEC); b = ap(s[s.index('"""', 3) + 3:], REP).replace('\n\n\n' + f + '_fit(', '\n\n\n' + d + '\n\n\n' + f + '_fit(', 1)
    assert m[m.index('"""', 3) + 3:].startswith(b.rstrip() + '\n\n\nREP = '), 'kern276.py is not kern183.py with the new address'
