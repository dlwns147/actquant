"""E-0098 exec_19 gdn98u: gdn98k kernel v4 (_p1 / _p2) without the fp32 pre-encode block X between the two passes.
v4 writes O' (fp32 [rows, H, 128, 128], 1 GiB at 512 rows x 32 heads) in _p1 and reads it back in _p2: 2 GiB of traffic per GDN layer
per step, more than the codes themselves (~0.2 GB). Here _p1u (= _p1 with WX = 0) skips that store and _p2u RECOMPUTES its column block
of O' = a (x - beta k (k^T x)) + R_0 v_0^T from the OLD codes (AUXO = a copy of the aux bytes taken before the step, because _p2u blocks
rewrite the shared row factors), QN / QNS (R_j written by _p1u) and a copy of queue slot 0 (QV0 / QVS0, because block 0 shifts the queue).
Same expressions as _p1 (PW rows only, M > 0); the row factor still comes from _p1's block sums PS. Bitwise equality to v4 is tested
(test19.py), not assumed (reduction order inside a kernel is the compiler's)."""
import triton
import triton.language as tl
from gdn98k import _dec_blk3, _enc_blk3, _fp8, _half   # noqa: F401


@triton.jit
def _p1u(Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, NB, NA, QP, QPS, QV, QVS, X, PS, QN, QNS, XS, AP, PK, scale,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
        L2: tl.constexpr, CHECK: tl.constexpr, CB: tl.constexpr, WX: tl.constexpr):
    """pass 1 of _step_s3 for column block cb = program_id(1): decode, logical state, GDN step, o, PW terms, O' -> X (pre-encode block),
    PS[pid, cb] = sum over the block's columns of |O'| per row; block 0 also writes R_j = fp8(A p_j) (codes QN, scales QNS) for pass 2."""
    pid = tl.program_id(0); cb = tl.program_id(1); r = pid // H; h = pid % H
    b = tl.load(META + h * 4); co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K); cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    bk = beta * k
    x = _dec_blk3(CODES, AUX, cbase, abase, b, kk, cc_, cb, K, V, CB)
    s = x
    if M > 0:
        jj = tl.arange(0, M); qr = (r * M + jj) * H + h
        P = tl.load(QP + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
        if cb == 0:
            tl.store(QN + (pid.to(tl.int64) * M + jj[:, None]) * K + kk[None, :], Rc.to(tl.uint8, bitcast=True))
            tl.store(QNS + pid * M + jj, Rs)
            if CHECK:
                tl.store(AP + qr[:, None] * K + kk[None, :], Ap); tl.store(PK + pid * K + kk, bk)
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
    if M > 0:
        Vb = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None]
        dl = tl.sum(cj[:, None] * Vb, 0)
        o = o.to(tl.bfloat16).to(tl.float32) + dl
        t = tl.sum(k[:, None] * x, 0)
        om = a * (x - bk[:, None] * t[None, :])
        v0 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0)
        om = om + r0[:, None] * v0[None, :]
    else:
        om = st
    tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
    if CHECK:
        tl.store(XS + xbase + off2, st)
    if b == 16:
        tl.store(AUX + abase + off2, st.to(tl.float16))
    else:
        if WX:
            tl.store(X + xbase + off2, om)
        tl.store(PS + (pid.to(tl.int64) * (V // CB) + cb) * K + kk, tl.sum(tl.abs(om), 1))


@triton.jit
def _p2u(Kp, Vp, Bp, Gp, AUXO, QV0, QVS0, META, Wt, CODES, AUX, NB, NA, QP, QPS, QV, QVS, X, PS, QN, QNS,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
        L2: tl.constexpr, CB: tl.constexpr):
    """pass 2: encode block cb of X with the row factor from the block sums PS (fixed order 0..V/CB-1); block 0 shifts the PW queue
    (R_1..R_7 from QN / QNS, then fp8(beta k), fp8(v); scales 0 on pivot heads for the new entry)."""
    pid = tl.program_id(0); cb = tl.program_id(1); r = pid // H; h = pid % H
    b = tl.load(META + h * 4); co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K); cc_ = cb * CB + tl.arange(0, CB)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    if b != 16:
        w = tl.load(Wt + h * K + kk)
        rs = tl.load(PS + (pid.to(tl.int64) * (V // CB)) * K + kk)
        for i in tl.static_range(1, V // CB):
            rs = rs + tl.load(PS + (pid.to(tl.int64) * (V // CB) + i) * K + kk)
        rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
        hk0 = r * HK + h // REP
        k0 = tl.load(Kp + hk0 * K + kk).to(tl.float32)
        if L2:
            k0 = k0 * (1.0 / tl.sqrt(tl.sum(k0 * k0, 0) + 1e-6))
        a0 = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta0 = tl.load(Bp + pid).to(tl.float32)
        bk0 = beta0 * k0
        x = _dec_blk3(CODES, AUXO, cbase, abase, b, kk, cc_, cb, K, V, CB)
        t = tl.sum(k0[:, None] * x, 0)
        om = a0 * (x - bk0[:, None] * t[None, :])
        r0 = tl.load(QN + (pid.to(tl.int64) * M) * K + kk).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QNS + pid * M)
        v0 = tl.load(QV0 + pid.to(tl.int64) * V + cc_).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS0 + pid)
        om = om + r0[:, None] * v0[None, :]
        _enc_blk3(om, w, b, rfv, CODES, AUX, cbase, abase, kk, cc_, cb, K, V, CB)
    if M > 0:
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
            live = tl.where(b == 16, 0.0, 1.0)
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
