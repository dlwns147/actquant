"""E-0098 exec_15: state codec fused into the one-token GDN step (engine98k). One Triton program per (row, value head) does, in registers:
  S3_GGA44   decode codes -> S; GDN step (S <- S e^g; delta = (v - S^T k) beta; S <- S + k delta^T; o = S^T q); encode S (GGA@44,
             statecodecs.fit_codes rtn: row factors, column max, codes, LS column refit, codes again; fp16 pivot heads store S itself).
  S2_GGA_PW  decode codes -> O; logical S = O + sum_j p_j v_j^T (queue order); GDN step on S -> o, S_out; PureWrite: A p_j,
             R_j = fp8(A p_j), o += sum_j ((R_j - A p_j)^T q) v_j (o rounded to bf16 first, as state98f); O' = A O + R_0 v_0^T
             (A x = a (x - beta k (k^T x))), encode O' (pivot heads: fp16 of S_out); queue shift (R_1..R_7, fp8(beta k) / fp8(v)).
  BF16       (Sb) gdn98f._gdn1 with the bf16 state loaded / stored by the kernel (same arithmetic, same 32-column blocks -> bitwise
             equal to engine98j's copy-in / fused step / copy-out).
The codec's own rule re-encodes every decoded token for all three kinds (statequant PureWrite.step quantizes O every token; GGA@44
every write; Sb casts every write), so the encode is fused into the same kernel, not skipped.
Numerics vs engine98j (state98f 'exact' encode + engine98i fused GDN): the same formulas with IEEE division / sqrt, round-half-even,
no FMA contraction; NOT bitwise: (1) the row-mean / group-mean / LS column-sum reductions run in another order than torch's before
an fp16 rounding (state98f E98G_ENC=fused measured 1.66 % of heads with a 1-code difference); (2) the GDN column sums run over the
whole 128-row tile (engine98i: 32-column blocks, same rows); (3) q / k are normalised once with 1 / sqrt(sum + 1e-6) (statequant's
PW terms use torch.rsqrt). engine98k reports the size of these differences (oracle check, same-input compare, teacher forcing)."""
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _half(x):
    return tl.minimum(tl.maximum(x, 5.960464477539063e-08), 65504.0).to(tl.float16).to(tl.float32)


@triton.jit
def _codes(y, two, qmax):
    z2 = tl.where(y >= 0, 1.0, -1.0) * tl.where(tl.abs(y) >= 2, 3.0, 1.0)
    zr = tl.minimum(tl.maximum(libdevice.rint(y), -qmax), qmax)
    return tl.where(two, z2, zr)


@triton.jit
def _dec_tile(CODES, AUX, cbase, abase, b, kk, vv, K: tl.constexpr, V: tl.constexpr):
    """state98f._dec for one (row, head): -> fp32 [K, V]."""
    full = (kk[:, None] < K) & (vv[None, :] < V)
    if b == 16:
        x = tl.load(AUX + abase + kk[:, None] * V + vv[None, :]).to(tl.float32)
    else:
        two = b == 2
        nbg = b // 2; RB = (V * b) // 8; g = tl.arange(0, V // 4)
        word = tl.zeros([K, V // 4], tl.int64)
        for j in tl.static_range(4):
            m = (kk[:, None] < K) & (g[None, :] < V // 4) & (j < nbg)
            byt = tl.load(CODES + cbase + kk[:, None] * RB + g[None, :] * nbg + j, mask=m, other=0)
            word = word | (byt.to(tl.int64) << (8 * j))
        sh = (tl.arange(0, 4) * b).to(tl.int64)
        c3 = (word[:, :, None] >> sh[None, None, :]) & ((1 << b) - 1)
        code = tl.reshape(c3, [K, V]).to(tl.float32)
        z = tl.where(two, code * 2 - 3, code - ((1 << (b - 1)) - 1).to(tl.float32))
        rg = tl.load(AUX + abase + kk[:, None] * (V // 32) + (vv // 32)[None, :], mask=full & two, other=0.0).to(tl.float32)
        rf = tl.load(AUX + abase + kk, mask=(kk < K) & (b != 2), other=0.0).to(tl.float32)
        nr = tl.where(two, K * V // 32, K)
        cc = tl.load(AUX + abase + nr + vv).to(tl.float32)
        rr = tl.where(two, rg, rf[:, None])
        x = (rr * cc[None, :]) * z
    return x


@triton.jit
def _enc_tile(x, src16, w, b, CODES, AUX, cbase, abase, kk, vv, K: tl.constexpr, V: tl.constexpr):
    """state98f._enc (statecodecs.fit_codes, GGA rtn) of one (row, head) tile x [K, V] fp32; b == 16: fp16 of src16."""
    off2 = kk[:, None] * V + vv[None, :]
    if b == 16:
        tl.store(AUX + abase + off2, src16.to(tl.float16))
    else:
        two = b == 2
        qmax = tl.where(two, 3.0, ((1 << (b - 1)) - 1).to(tl.float32))
        ax = tl.abs(x)
        mf = tl.sum(ax, 1) * (1.0 / V)
        rf = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mf, 1e-20), w)))
        mg = tl.sum(tl.reshape(ax, [K, V // 32, 32]), 2) * (1.0 / 32)
        rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w[:, None])))
        rgf = tl.reshape(tl.broadcast_to(rg[:, :, None], [K, V // 32, 32]), [K, V])
        rr = tl.where(two, rgf, rf[:, None])
        y0 = tl.div_rn(x, rr)
        c0 = _half(tl.max(tl.div_rn(tl.abs(y0), qmax), 0))
        z = _codes(tl.div_rn(y0, c0[None, :]), two, qmax)
        vq = rr * z
        ww = (w * w)[:, None]
        num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
        c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
        z = _codes(tl.div_rn(y0, c[None, :]), two, qmax)
        off = tl.where(two, (z + 3.0) * 0.5, z + qmax).to(tl.int64)
        sh = (tl.arange(0, 4) * b).to(tl.int64)
        word = tl.sum(tl.reshape(off, [K, V // 4, 4]) << sh[None, None, :], 2)
        nbg = b // 2; RB = (V * b) // 8; g = tl.arange(0, V // 4)
        for j in tl.static_range(4):
            m = (kk[:, None] < K) & (g[None, :] < V // 4) & (j < nbg)
            tl.store(CODES + cbase + kk[:, None] * RB + g[None, :] * nbg + j, ((word >> (8 * j)) & 255).to(tl.uint8), mask=m)
        gi = tl.arange(0, V // 32)
        tl.store(AUX + abase + kk[:, None] * (V // 32) + gi[None, :], rg.to(tl.float16), mask=(kk[:, None] < K) & two)
        tl.store(AUX + abase + kk, rf.to(tl.float16), mask=(kk < K) & (b != 2))
        nr = tl.where(two, K * V // 32, K)
        tl.store(AUX + abase + nr + vv, c.to(tl.float16))


@triton.jit
def _fp8(x, AX: tl.constexpr):
    """statequant fp8_vec per vector along axis AX: -> (fp8 codes, scale) with codes.f32 * scale == fp8_vec(x) (scale 0 for 0)."""
    amax = tl.max(tl.abs(x), AX)
    s = tl.div_rn(amax, 448.0)
    safe = tl.where(s > 0, s, 1.0)
    if AX == 1:
        y = tl.div_rn(x, safe[:, None])
    else:
        y = tl.div_rn(x, safe)
    c = tl.minimum(tl.maximum(y, -448.0), 448.0).to(tl.float8e4nv)
    return c, tl.where(s > 0, safe, 0.0)


@triton.jit
def _step_s(Qp, Kp, Vp, Gp, Bp, O, META, Wt, CODES, AUX, NB, NA, QP, QPS, QV, QVS, XO, XS, AP, PK, scale,
            H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
            L2: tl.constexpr, CHECK: tl.constexpr):
    pid = tl.program_id(0); r = pid // H; h = pid % H
    b = tl.load(META + h * 4); co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K); vv = tl.arange(0, V); off2 = kk[:, None] * V + vv[None, :]
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    v = tl.load(Vp + pid * V + vv).to(tl.float32)
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    w = tl.load(Wt + h * K + kk)
    x = _dec_tile(CODES, AUX, cbase, abase, b, kk, vv, K, V)                        # S3: S;  S2: O
    s = x
    if M > 0:
        for j in tl.static_range(M):                                                 # logical S = O + sum_j p_j v_j^T, queue order
            qi = (r * M + j) * H + h
            p = tl.load(QP + qi * K + kk).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qi)
            vj = tl.load(QV + qi * V + vv).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qi)
            s = s + p[:, None] * vj[None, :]
    st = s * a                                                                        # GDN step (gdn98f._gdn1 arithmetic)
    kv = tl.sum(st * k[:, None], 0)
    delta = (v - kv) * beta
    st = st + k[:, None] * delta[None, :]
    o = tl.sum(st * q[:, None], 0)
    if M > 0:
        jj = tl.arange(0, M)
        qr = (r * M + jj) * H + h                                                     # [M]
        Pc = tl.load(QP + qr[:, None] * K + kk[None, :])
        P = Pc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
        Vc = tl.load(QV + qr[:, None] * V + vv[None, :]); Vs = tl.load(QVS + qr)
        Vq = Vc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Vs[:, None]
        bk = beta * k
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])               # PureWrite._A on each queued p
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        dl = tl.sum(cj[:, None] * Vq, 0)
        o = o.to(tl.bfloat16).to(tl.float32) + dl
        t = tl.sum(k[:, None] * x, 0)                                                 # O' = A O + R_0 v_0^T
        om = a * (x - bk[:, None] * t[None, :])
        r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0); v0 = tl.sum(tl.where(jj[:, None] == 0, Vq, 0.0), 0)
        om = om + r0[:, None] * v0[None, :]
        pc, ps = _fp8(bk, 0); vc, vs = _fp8(v, 0)
        live = tl.where(b == 16, 0.0, 1.0)
        if CHECK:
            tl.store(XO + pid.to(tl.int64) * K * V + off2, om); tl.store(XS + pid.to(tl.int64) * K * V + off2, st)
            tl.store(AP + qr[:, None] * K + kk[None, :], Ap); tl.store(PK + pid * K + kk, bk)
        tl.debug_barrier()                                                            # every queue load of this (row, head) is done
        sm = (jj >= 1)
        qs = (r * M + jj - 1) * H + h
        tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
        tl.store(QPS + qs, Rs, mask=sm)
        tl.store(QV + qs[:, None] * V + vv[None, :], Vc, mask=sm[:, None] & (vv[None, :] < V))
        tl.store(QVS + qs, Vs, mask=sm)
        ql = (r * M + M - 1) * H + h
        tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps * live)
        tl.store(QV + ql * V + vv, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs * live)
        _enc_tile(om, st, w, b, CODES, AUX, cbase, abase, kk, vv, K, V)
    else:
        if CHECK:
            tl.store(XO + pid.to(tl.int64) * K * V + off2, st); tl.store(XS + pid.to(tl.int64) * K * V + off2, st)
        _enc_tile(st, st, w, b, CODES, AUX, cbase, abase, kk, vv, K, V)
    tl.store(O + pid * V + vv, o.to(tl.bfloat16))


@triton.jit
def _gdn1b(Qp, Kp, Vp, Gp, Bp, S, O, scale, H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
           BV: tl.constexpr, L2: tl.constexpr):
    """gdn98f._gdn1 with a bf16 state (load -> fp32, store -> bf16 round-to-nearest-even) and GQA indexing in the kernel."""
    bh = tl.program_id(0); vb = tl.program_id(1)
    hk = (bh // H) * HK + (bh % H) // REP
    k_ = tl.arange(0, DK); v_ = vb * BV + tl.arange(0, BV)
    q = tl.load(Qp + hk * DK + k_).to(tl.float32); k = tl.load(Kp + hk * DK + k_).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    v = tl.load(Vp + bh * DV + v_).to(tl.float32)
    g = tl.exp(tl.load(Gp + bh).to(tl.float32)); beta = tl.load(Bp + bh).to(tl.float32)
    sp = S + bh.to(tl.int64) * DK * DV + k_[:, None] * DV + v_[None, :]
    st = tl.load(sp).to(tl.float32) * g
    kv = tl.sum(st * k[:, None], 0)
    delta = (v - kv) * beta
    st = st + k[:, None] * delta[None, :]
    tl.store(sp, st.to(tl.bfloat16))
    tl.store(O + bh * DV + v_, tl.sum(st * q[:, None], 0).to(tl.bfloat16))


# ================================================================================================ v2: column blocks (exec_15 bench0:
# the whole-tile kernel spills 126-594 registers per thread, 1.8-2.5 ms per layer call at 128 rows on H200)
@triton.jit
def _dec_blk(CODES, AUX, cbase, abase, b, kk, cc_, cb: tl.constexpr, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr):
    """_dec_tile on the columns cc_ = cb * CB + [0, CB) -> fp32 [K, CB]."""
    full = (kk[:, None] < K) & (cc_[None, :] < V)
    if b == 16:
        x = tl.load(AUX + abase + kk[:, None] * V + cc_[None, :]).to(tl.float32)
    else:
        two = b == 2
        nbg = b // 2; RB = (V * b) // 8; gl = tl.arange(0, CB // 4); g = cb * (CB // 4) + gl
        word = tl.zeros([K, CB // 4], tl.int64)
        for j in tl.static_range(4):
            m = (kk[:, None] < K) & (gl[None, :] < CB // 4) & (j < nbg)
            byt = tl.load(CODES + cbase + kk[:, None] * RB + g[None, :] * nbg + j, mask=m, other=0)
            word = word | (byt.to(tl.int64) << (8 * j))
        sh = (tl.arange(0, 4) * b).to(tl.int64)
        c3 = (word[:, :, None] >> sh[None, None, :]) & ((1 << b) - 1)
        code = tl.reshape(c3, [K, CB]).to(tl.float32)
        z = tl.where(two, code * 2 - 3, code - ((1 << (b - 1)) - 1).to(tl.float32))
        rg = tl.load(AUX + abase + kk[:, None] * (V // 32) + (cc_ // 32)[None, :], mask=full & two, other=0.0).to(tl.float32)
        rf = tl.load(AUX + abase + kk, mask=(kk < K) & (b != 2), other=0.0).to(tl.float32)
        nr = tl.where(two, K * V // 32, K)
        ccv = tl.load(AUX + abase + nr + cc_).to(tl.float32)
        rr = tl.where(two, rg, rf[:, None])
        x = (rr * ccv[None, :]) * z
    return x


@triton.jit
def _enc_blk(x, w, b, rfv, CODES, AUX, cbase, abase, kk, cc_, cb: tl.constexpr, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr):
    """_enc_tile on one block of CB = 32 columns (= one 2-bit group); rfv = the row factor from the full-row mean (fp16-rounded)."""
    two = b == 2
    qmax = tl.where(two, 3.0, ((1 << (b - 1)) - 1).to(tl.float32))
    ax = tl.abs(x)
    mg = tl.sum(ax, 1) * (1.0 / 32)
    rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w)))
    rr = tl.where(two, rg, rfv)[:, None]
    y0 = tl.div_rn(x, rr)
    c0 = _half(tl.max(tl.div_rn(tl.abs(y0), qmax), 0))
    z = _codes(tl.div_rn(y0, c0[None, :]), two, qmax)
    vq = rr * z
    ww = (w * w)[:, None]
    num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
    c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
    z = _codes(tl.div_rn(y0, c[None, :]), two, qmax)
    off = tl.where(two, (z + 3.0) * 0.5, z + qmax).to(tl.int64)
    sh = (tl.arange(0, 4) * b).to(tl.int64)
    word = tl.sum(tl.reshape(off, [K, CB // 4, 4]) << sh[None, None, :], 2)
    nbg = b // 2; RB = (V * b) // 8; gl = tl.arange(0, CB // 4); g = cb * (CB // 4) + gl
    for j in tl.static_range(4):
        m = (kk[:, None] < K) & (gl[None, :] < CB // 4) & (j < nbg)
        tl.store(CODES + cbase + kk[:, None] * RB + g[None, :] * nbg + j, ((word >> (8 * j)) & 255).to(tl.uint8), mask=m)
    tl.store(AUX + abase + kk * (V // 32) + cb, rg.to(tl.float16), mask=(kk < K) & two)
    if cb == 0:
        tl.store(AUX + abase + kk, rfv.to(tl.float16), mask=(kk < K) & (b != 2))
    nr = tl.where(two, K * V // 32, K)
    tl.store(AUX + abase + nr + cc_, c.to(tl.float16))


@triton.jit
def _step_s2(Qp, Kp, Vp, Gp, Bp, O, META, Wt, CODES, AUX, NB, NA, QP, QPS, QV, QVS, X, XS, AP, PK, scale,
             H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
             L2: tl.constexpr, CHECK: tl.constexpr, CB: tl.constexpr):
    """_step_s in column blocks of CB = 32: pass 1 per block (decode, logical state, GDN step, o, PW terms, O') writes the pre-encode
    block to the fp32 scratch X (the store's unused decode scratch; in CHECK mode X = XO) and sums |O'| per row; pass 2 reads the
    blocks back and encodes them with the full-row factor. Per-column math is the same as _step_s; the row mean is a sum of 4 block
    sums (another order)."""
    pid = tl.program_id(0); r = pid // H; h = pid % H
    b = tl.load(META + h * 4); co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    w = tl.load(Wt + h * K + kk)
    bk = beta * k
    if M > 0:
        jj = tl.arange(0, M); qr = (r * M + jj) * H + h
        Pc = tl.load(QP + qr[:, None] * K + kk[None, :])
        P = Pc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
        Vs = tl.load(QVS + qr)
        vall = tl.arange(0, V)
        Vc = tl.load(QV + qr[:, None] * V + vall[None, :])
        if CHECK:
            tl.store(AP + qr[:, None] * K + kk[None, :], Ap); tl.store(PK + pid * K + kk, bk)
    rs = tl.zeros([K], tl.float32)
    for cb in tl.static_range(V // CB):
        cc_ = cb * CB + tl.arange(0, CB)
        off2 = kk[:, None] * V + cc_[None, :]
        x = _dec_blk(CODES, AUX, cbase, abase, b, kk, cc_, cb, K, V, CB)
        s = x
        if M > 0:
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
            Vb = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * Vs[:, None]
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
            tl.store(X + xbase + off2, om)
            rs = rs + tl.sum(tl.abs(om), 1)
    if M > 0:
        pc, ps = _fp8(bk, 0)
        vfull = tl.load(Vp + pid * V + vall).to(tl.float32)
        vc, vs = _fp8(vfull, 0)
        live = tl.where(b == 16, 0.0, 1.0)
        tl.debug_barrier()                                                            # every queue load of this (row, head) is done
        sm = (jj >= 1)
        qs = (r * M + jj - 1) * H + h
        tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
        tl.store(QPS + qs, Rs, mask=sm)
        tl.store(QV + qs[:, None] * V + vall[None, :], Vc, mask=sm[:, None] & (vall[None, :] < V))
        tl.store(QVS + qs, Vs, mask=sm)
        ql = (r * M + M - 1) * H + h
        tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps * live)
        tl.store(QV + ql * V + vall, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs * live)
    if b != 16:
        rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
        tl.debug_barrier()                                                            # pass-1 blocks of X visible to every thread
        for cb in tl.static_range(V // CB):
            cc_ = cb * CB + tl.arange(0, CB)
            om = tl.load(X + xbase + kk[:, None] * V + cc_[None, :])
            _enc_blk(om, w, b, rfv, CODES, AUX, cbase, abase, kk, cc_, cb, K, V, CB)


# ================================================================================================ v3: cheaper integer work
# (exec_15 fix: the GGA plan has 6-bit heads; a 6-bit code can cross a byte boundary, so the decode reads bytes i and i + 1)
@triton.jit
def _dec_blk3(CODES, AUX, cbase, abase, b, kk, cc_, cb: tl.constexpr, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr):
    """_dec_tile on the columns cc_ = cb * CB + [0, CB) -> fp32 [K, CB]."""
    full = (kk[:, None] < K) & (cc_[None, :] < V)
    if b == 16:
        x = tl.load(AUX + abase + kk[:, None] * V + cc_[None, :]).to(tl.float32)
    else:
        two = b == 2
        RB = (V * b) // 8
        bit = cc_ * b                                      # a code may straddle two bytes (b = 6): read a 16-bit window
        bi = (bit >> 3)[None, :]
        lo = tl.load(CODES + cbase + kk[:, None] * RB + bi).to(tl.int32)
        hi = tl.load(CODES + cbase + kk[:, None] * RB + bi + 1, mask=(kk[:, None] < K) & (bi + 1 < RB), other=0).to(tl.int32)
        code = (((lo | (hi << 8)) >> (bit & 7)[None, :]) & ((1 << b) - 1)).to(tl.float32)
        z = tl.where(two, code * 2 - 3, code - ((1 << (b - 1)) - 1).to(tl.float32))
        rg = tl.load(AUX + abase + kk[:, None] * (V // 32) + (cc_ // 32)[None, :], mask=full & two, other=0.0).to(tl.float32)
        rf = tl.load(AUX + abase + kk, mask=(kk < K) & (b != 2), other=0.0).to(tl.float32)
        nr = tl.where(two, K * V // 32, K)
        ccv = tl.load(AUX + abase + nr + cc_).to(tl.float32)
        rr = tl.where(two, rg, rf[:, None])
        x = (rr * ccv[None, :]) * z
    return x


@triton.jit
def _enc_blk3(x, w, b, rfv, CODES, AUX, cbase, abase, kk, cc_, cb: tl.constexpr, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr):
    """_enc_tile on one block of CB = 32 columns (= one 2-bit group); rfv = the row factor from the full-row mean (fp16-rounded)."""
    two = b == 2
    qmax = tl.where(two, 3.0, ((1 << (b - 1)) - 1).to(tl.float32))
    ax = tl.abs(x)
    mg = tl.sum(ax, 1) * (1.0 / 32)
    rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w)))
    rr = tl.where(two, rg, rfv)[:, None]
    y0 = tl.div_rn(x, rr)
    c0 = _half(tl.div_rn(tl.max(tl.abs(y0), 0), qmax))
    z = _codes(tl.div_rn(y0, c0[None, :]), two, qmax)
    vq = rr * z
    ww = (w * w)[:, None]
    num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
    c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
    z = _codes(tl.div_rn(y0, c[None, :]), two, qmax)
    off = tl.where(two, (z + 3.0) * 0.5, z + qmax).to(tl.int32)
    sh = tl.arange(0, 4) * b
    word = tl.sum(tl.reshape(off, [K, CB // 4, 4]) << sh[None, None, :], 2)
    nbg = b // 2; RB = (V * b) // 8; gl = tl.arange(0, CB // 4); g = cb * (CB // 4) + gl
    for j in tl.static_range(4):
        m = (kk[:, None] < K) & (gl[None, :] < CB // 4) & (j < nbg)
        tl.store(CODES + cbase + kk[:, None] * RB + g[None, :] * nbg + j, ((word >> (8 * j)) & 255).to(tl.uint8), mask=m)
    tl.store(AUX + abase + kk * (V // 32) + cb, rg.to(tl.float16), mask=(kk < K) & two)
    if cb == 0:
        tl.store(AUX + abase + kk, rfv.to(tl.float16), mask=(kk < K) & (b != 2))
    nr = tl.where(two, K * V // 32, K)
    tl.store(AUX + abase + nr + cc_, c.to(tl.float16))


@triton.jit
def _step_s3(Qp, Kp, Vp, Gp, Bp, O, META, Wt, CODES, AUX, NB, NA, QP, QPS, QV, QVS, X, XS, AP, PK, scale,
             H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
             L2: tl.constexpr, CHECK: tl.constexpr, CB: tl.constexpr):
    """v3 = _step_s2 with _dec_blk3 / _enc_blk3 (byte-gather decode, int32 packing, one division per column for c0; same values).
    v2: _step_s in column blocks of CB = 32: pass 1 per block (decode, logical state, GDN step, o, PW terms, O') writes the pre-encode
    block to the fp32 scratch X (the store's unused decode scratch; in CHECK mode X = XO) and sums |O'| per row; pass 2 reads the
    blocks back and encodes them with the full-row factor. Per-column math is the same as _step_s; the row mean is a sum of 4 block
    sums (another order)."""
    pid = tl.program_id(0); r = pid // H; h = pid % H
    b = tl.load(META + h * 4); co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    w = tl.load(Wt + h * K + kk)
    bk = beta * k
    if M > 0:
        jj = tl.arange(0, M); qr = (r * M + jj) * H + h
        Pc = tl.load(QP + qr[:, None] * K + kk[None, :])
        P = Pc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
        Vs = tl.load(QVS + qr)
        vall = tl.arange(0, V)
        Vc = tl.load(QV + qr[:, None] * V + vall[None, :])
        if CHECK:
            tl.store(AP + qr[:, None] * K + kk[None, :], Ap); tl.store(PK + pid * K + kk, bk)
    rs = tl.zeros([K], tl.float32)
    for cb in tl.static_range(V // CB):
        cc_ = cb * CB + tl.arange(0, CB)
        off2 = kk[:, None] * V + cc_[None, :]
        x = _dec_blk3(CODES, AUX, cbase, abase, b, kk, cc_, cb, K, V, CB)
        s = x
        if M > 0:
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
            Vb = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * Vs[:, None]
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
            tl.store(X + xbase + off2, om)
            rs = rs + tl.sum(tl.abs(om), 1)
    if M > 0:
        pc, ps = _fp8(bk, 0)
        vfull = tl.load(Vp + pid * V + vall).to(tl.float32)
        vc, vs = _fp8(vfull, 0)
        live = tl.where(b == 16, 0.0, 1.0)
        tl.debug_barrier()                                                            # every queue load of this (row, head) is done
        sm = (jj >= 1)
        qs = (r * M + jj - 1) * H + h
        tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
        tl.store(QPS + qs, Rs, mask=sm)
        tl.store(QV + qs[:, None] * V + vall[None, :], Vc, mask=sm[:, None] & (vall[None, :] < V))
        tl.store(QVS + qs, Vs, mask=sm)
        ql = (r * M + M - 1) * H + h
        tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps * live)
        tl.store(QV + ql * V + vall, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs * live)
    if b != 16:
        rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
        tl.debug_barrier()                                                            # pass-1 blocks of X visible to every thread
        for cb in tl.static_range(V // CB):
            cc_ = cb * CB + tl.arange(0, CB)
            om = tl.load(X + xbase + kk[:, None] * V + cc_[None, :])
            _enc_blk3(om, w, b, rfv, CODES, AUX, cbase, abase, kk, cc_, cb, K, V, CB)


# ================================================================================================ v4: two kernels over (row, head, column block)
# (v3 at 128 rows: 254-255 registers per thread -> ~2 programs per SM, latency bound; v4 has 4x more independent programs)
@triton.jit
def _p1(Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, NB, NA, QP, QPS, QV, QVS, X, PS, QN, QNS, XS, AP, PK, scale,
        H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
        L2: tl.constexpr, CHECK: tl.constexpr, CB: tl.constexpr):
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
        tl.store(X + xbase + off2, om)
        tl.store(PS + (pid.to(tl.int64) * (V // CB) + cb) * K + kk, tl.sum(tl.abs(om), 1))


@triton.jit
def _p2(Kp, Vp, Bp, META, Wt, CODES, AUX, NB, NA, QP, QPS, QV, QVS, X, PS, QN, QNS,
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
        om = tl.load(X + xbase + kk[:, None] * V + cc_[None, :])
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
