"""E-0098 exec_21 gdn98x: gdn98k v4 (_p1 / _p2) rewritten for (1) decomposition and (2) speed, same expressions.
_p1x / _p2x = _p1 / _p2 with
  * BC (constexpr bit class): BC = 0 -> b read from META at run time (= v4: both the 2-bit and the n-bit branches are evaluated and
    tl.where-selected); BC in {2, 4, 6, 8, 16} -> the launch covers only the heads of that width (head list HL, NC heads), b is a
    compile-time constant, so only one branch exists (same formulas -> expected bitwise equal to v4; tested, not assumed).
  * ablation switches (timing only, results are garbage when off): DEC (decode codes), QAP (A p_j, fp8 R_j, c_j, r_0),
    QLOOP (logical S = O + sum_j p_j v_j^T), PWT (PW o-correction + O' = A O + R_0 v_0^T), WX (store O' block X and row sums PS);
    pass 2: ENC (scale fit + codes + pack + store), QSH (PW queue shift).
  * HOIST: the queue terms (A p_j, R_j = fp8, c_j) are computed once per (row, head) by _p0x (grid rows x heads) instead of once per
    column block (4x) inside _p1x; _p1x reads R_j (QN / QNS) and c_j (CJ) back. Same expressions; bitwise tested.
Never imported by production code (engine98u / vllm98 use gdn98k)."""
import triton
import triton.language as tl
from triton.language.extra import libdevice
from gdn98k import _fp8, _half, _dec_blk3, _enc_blk3


@triton.jit
def _codes_c(y, b: tl.constexpr, qmax):
    if b == 2:
        return tl.where(y >= 0, 1.0, -1.0) * tl.where(tl.abs(y) >= 2, 3.0, 1.0)
    else:
        return tl.minimum(tl.maximum(libdevice.rint(y), -qmax), qmax)


@triton.jit
def _dec_c(CODES, AUX, cbase, abase, b, kk, cc_, cb: tl.constexpr, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr,
           BC: tl.constexpr, DEC: tl.constexpr):
    """_dec_blk3 (gdn98k) with b constexpr when BC != 0."""
    full = (kk[:, None] < K) & (cc_[None, :] < V)
    if not DEC:
        x = tl.zeros([K, CB], tl.float32) + tl.load(AUX + abase).to(tl.float32)
    elif BC == 16:
        x = tl.load(AUX + abase + kk[:, None] * V + cc_[None, :]).to(tl.float32)
    elif BC == 0:
        x = _dec_blk3(CODES, AUX, cbase, abase, b, kk, cc_, cb, K, V, CB)
    else:
        RB: tl.constexpr = (V * BC) // 8
        if BC == 8:
            code = tl.load(CODES + cbase + kk[:, None] * RB + cc_[None, :]).to(tl.int32).to(tl.float32)
        elif BC == 4:
            byt = tl.load(CODES + cbase + kk[:, None] * RB + (cc_ >> 1)[None, :]).to(tl.int32)
            code = ((byt >> ((cc_ & 1) * 4)[None, :]) & 15).to(tl.float32)
        elif BC == 2:
            byt = tl.load(CODES + cbase + kk[:, None] * RB + (cc_ >> 2)[None, :]).to(tl.int32)
            code = ((byt >> ((cc_ & 3) * 2)[None, :]) & 3).to(tl.float32)
        else:
            bit = cc_ * BC
            bi = (bit >> 3)[None, :]
            lo = tl.load(CODES + cbase + kk[:, None] * RB + bi).to(tl.int32)
            hi = tl.load(CODES + cbase + kk[:, None] * RB + bi + 1, mask=(kk[:, None] < K) & (bi + 1 < RB), other=0).to(tl.int32)
            code = (((lo | (hi << 8)) >> (bit & 7)[None, :]) & ((1 << BC) - 1)).to(tl.float32)
        if BC == 2:
            z = code * 2 - 3
            rr = tl.load(AUX + abase + kk[:, None] * (V // 32) + (cc_ // 32)[None, :]).to(tl.float32)
            ccv = tl.load(AUX + abase + K * V // 32 + cc_).to(tl.float32)
            x = (rr * ccv[None, :]) * z
        else:
            z = code - ((1 << (BC - 1)) - 1)
            rf = tl.load(AUX + abase + kk).to(tl.float32)
            ccv = tl.load(AUX + abase + K + cc_).to(tl.float32)
            x = (rf[:, None] * ccv[None, :]) * z
    return x


@triton.jit
def _enc_c(x, w, b, rfv, CODES, AUX, cbase, abase, kk, cc_, cb: tl.constexpr, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr,
           BC: tl.constexpr):
    """_enc_blk3 (gdn98k) with b constexpr when BC != 0 (BC == 0: run-time b, = _enc_blk3)."""
    if BC == 0:
        _enc_blk3(x, w, b, rfv, CODES, AUX, cbase, abase, kk, cc_, cb, K, V, CB)
    else:
        qmax: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
        ww = (w * w)[:, None]
        if BC == 2:
            ax = tl.abs(x)
            mg = tl.sum(ax, 1) * (1.0 / 32)
            rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w)))
            rr = rg[:, None]
        else:
            rr = rfv[:, None]
        y0 = tl.div_rn(x, rr)
        c0 = _half(tl.div_rn(tl.max(tl.abs(y0), 0), qmax))
        z = _codes_c(tl.div_rn(y0, c0[None, :]), BC, qmax)
        vq = rr * z
        num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
        c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
        z = _codes_c(tl.div_rn(y0, c[None, :]), BC, qmax)
        RB: tl.constexpr = (V * BC) // 8
        if BC == 2:
            off = ((z + 3.0) * 0.5).to(tl.int32)
        else:
            off = (z + qmax).to(tl.int32)
        if BC == 8:
            tl.store(CODES + cbase + kk[:, None] * RB + cc_[None, :], off.to(tl.uint8))
        else:
            if BC == 3:
                sh = tl.arange(0, 8) * 3
                word = tl.sum(tl.reshape(off, [K, CB // 8, 8]) << sh[None, None, :], 2)
                gl = tl.arange(0, CB // 8); g = cb * (CB // 8) + gl
                for j in tl.static_range(3):
                    tl.store(CODES + cbase + kk[:, None] * RB + g[None, :] * 3 + j, ((word >> (8 * j)) & 255).to(tl.uint8))
            else:
                sh = tl.arange(0, 4) * BC
                word = tl.sum(tl.reshape(off, [K, CB // 4, 4]) << sh[None, None, :], 2)
                nbg: tl.constexpr = BC // 2
                gl = tl.arange(0, CB // 4); g = cb * (CB // 4) + gl
                for j in tl.static_range(nbg):
                    tl.store(CODES + cbase + kk[:, None] * RB + g[None, :] * nbg + j, ((word >> (8 * j)) & 255).to(tl.uint8))
        if BC == 2:
            tl.store(AUX + abase + kk * (V // 32) + cb, rg.to(tl.float16))
            tl.store(AUX + abase + K * V // 32 + cc_, c.to(tl.float16))
        else:
            if cb == 0:
                tl.store(AUX + abase + kk, rfv.to(tl.float16))
            tl.store(AUX + abase + K + cc_, c.to(tl.float16))


@triton.jit
def _ids(META, HL, H: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr):
    i = tl.program_id(0)
    if BC == 0:
        r = i // H; h = i % H
    else:
        r = i // NC; h = tl.load(HL + i % NC)
    return r, h, r * H + h


@triton.jit
def _p0x(Qp, Kp, Gp, Bp, META, QP, QPS, QN, QNS, CJ, HL, scale,
         H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, M: tl.constexpr, L2: tl.constexpr,
         NC: tl.constexpr, BC: tl.constexpr):
    """queue terms once per (row, head): R_j = fp8(A p_j) -> QN / QNS, c_j = (R_j - A p_j)^T q -> CJ (same expressions as _p1)."""
    r, h, pid = _ids(META, HL, H, NC, BC)
    kk = tl.arange(0, K)
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    bk = beta * k
    jj = tl.arange(0, M); qr = (r * M + jj) * H + h
    P = tl.load(QP + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
    Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
    Rc, Rs = _fp8(Ap, 1)
    Rv = Rc.to(tl.float32) * Rs[:, None]
    cj = tl.sum((Rv - Ap) * q[None, :], 1)
    tl.store(QN + (pid.to(tl.int64) * M + jj[:, None]) * K + kk[None, :], Rc.to(tl.uint8, bitcast=True))
    tl.store(QNS + pid * M + jj, Rs)
    tl.store(CJ + pid * M + jj, cj)


@triton.jit
def _p1x(Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, NB, NA, QP, QPS, QV, QVS, X, PS, QN, QNS, CJ, HL, scale,
         H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
         L2: tl.constexpr, CB: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, HOIST: tl.constexpr,
         DEC: tl.constexpr, QAP: tl.constexpr, QLOOP: tl.constexpr, PWT: tl.constexpr, WX: tl.constexpr, W=None, ONE: tl.constexpr = False):
    """gdn98k._p1 (CHECK = False) with the switches of the module doc. ONE (BC == 2 only): encode the block here (2-bit heads take their
    row factor per 32-column group = per block, so no full-row sum and no X round trip; _p2x then runs with ENC = 2 = skip)."""
    r, h, pid = _ids(META, HL, H, NC, BC)
    cb = tl.program_id(1)
    if BC == 0:
        b = tl.load(META + h * 4)
    else:
        b = BC
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K); cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    bk = beta * k
    x = _dec_c(CODES, AUX, cbase, abase, b, kk, cc_, cb, K, V, CB, BC, DEC)
    s = x
    jj = tl.arange(0, M); qr = (r * M + jj) * H + h
    if HOIST:
        Rc = tl.load(QN + (pid.to(tl.int64) * M + jj[:, None]) * K + kk[None, :]).to(tl.float8e4nv, bitcast=True)
        Rs = tl.load(QNS + pid * M + jj)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.load(CJ + pid * M + jj)
        r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
    elif QAP:
        P = tl.load(QP + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
        if cb == 0:
            tl.store(QN + (pid.to(tl.int64) * M + jj[:, None]) * K + kk[None, :], Rc.to(tl.uint8, bitcast=True))
            tl.store(QNS + pid * M + jj, Rs)
    else:
        cj = tl.zeros([M], tl.float32) + a; r0 = k
    if QLOOP:
        for j in tl.static_range(M):
            qi = (r * M + j) * H + h
            p = tl.load(QP + qi * K + kk).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qi)
            vj = tl.load(QV + qi * V + cc_).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qi)
            s = s + p[:, None] * vj[None, :]
    v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
    st = s * a
    kv = tl.sum(st * k[:, None], 0)
    delta = (v_ - kv) * beta
    st = st + k[:, None] * delta[None, :]
    o = tl.sum(st * q[:, None], 0)
    if PWT:
        Vb = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None]
        dl = tl.sum(cj[:, None] * Vb, 0)
        o = o.to(tl.bfloat16).to(tl.float32) + dl
        t = tl.sum(k[:, None] * x, 0)
        om = a * (x - bk[:, None] * t[None, :])
        v0 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0)
        om = om + r0[:, None] * v0[None, :]
    else:
        om = st + r0[:, None] * tl.sum(cj, 0)
    tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
    if BC == 16:
        tl.store(AUX + abase + off2, st.to(tl.float16))
    elif BC == 0:
        if b == 16:
            tl.store(AUX + abase + off2, st.to(tl.float16))
        else:
            if WX:
                tl.store(X + xbase + off2, om)
            tl.store(PS + (pid.to(tl.int64) * (V // CB) + cb) * K + kk, tl.sum(tl.abs(om), 1))
    elif ONE:
        _enc_c(om, tl.load(W + h * K + kk), BC, om, CODES, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC)
    else:
        if WX:
            tl.store(X + xbase + off2, om)
        tl.store(PS + (pid.to(tl.int64) * (V // CB) + cb) * K + kk, tl.sum(tl.abs(om), 1))


@triton.jit
def _p2x(Kp, Vp, Bp, META, Wt, CODES, AUX, NB, NA, QP, QPS, QV, QVS, X, PS, QN, QNS, HL,
         H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
         L2: tl.constexpr, CB: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, ENC: tl.constexpr, QSH: tl.constexpr):
    """gdn98k._p2 with the switches of the module doc."""
    r, h, pid = _ids(META, HL, H, NC, BC)
    cb = tl.program_id(1)
    if BC == 0:
        b = tl.load(META + h * 4)
    else:
        b = BC
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K); cc_ = cb * CB + tl.arange(0, CB)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    if BC != 16 and ENC != 2:
        if b != 16:
            w = tl.load(Wt + h * K + kk)
            rs = tl.load(PS + (pid.to(tl.int64) * (V // CB)) * K + kk)
            for i in tl.static_range(1, V // CB):
                rs = rs + tl.load(PS + (pid.to(tl.int64) * (V // CB) + i) * K + kk)
            rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
            om = tl.load(X + xbase + kk[:, None] * V + cc_[None, :])
            if ENC:
                _enc_c(om, w, b, rfv, CODES, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC)
            else:
                tl.store(AUX + abase + K + cc_, (tl.sum(om, 0) + tl.max(rfv, 0)).to(tl.float16))
    if QSH:
        if cb == 0:
            hk = r * HK + h // REP
            k = tl.load(Kp + hk * K + kk).to(tl.float32)
            if L2:
                k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
            beta = tl.load(Bp + pid).to(tl.float32)
            jj = tl.arange(0, M); qr = (r * M + jj) * H + h; vall = tl.arange(0, V)
            Rc = tl.load(QN + (pid.to(tl.int64) * M + jj[:, None]) * K + kk[None, :]); Rs = tl.load(QNS + pid * M + jj)
            Vc = tl.load(QV + qr[:, None] * V + vall[None, :]); Vs = tl.load(QVS + qr)
            pc, ps = _fp8(beta * k, 0)
            vc, vs = _fp8(tl.load(Vp + pid * V + vall).to(tl.float32), 0)
            live = 0.0 if BC == 16 else tl.where(b == 16, 0.0, 1.0)
            tl.debug_barrier()
            sm = (jj >= 1)
            qs = (r * M + jj - 1) * H + h
            tl.store(QP + qs[:, None] * K + kk[None, :], Rc, mask=sm[:, None] & (kk[None, :] < K))
            tl.store(QPS + qs, Rs, mask=sm)
            tl.store(QV + qs[:, None] * V + vall[None, :], Vc, mask=sm[:, None] & (vall[None, :] < V))
            tl.store(QVS + qs, Vs, mask=sm)
            ql = (r * M + M - 1) * H + h
            tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps * live)
            tl.store(QV + ql * V + vall, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs * live)
