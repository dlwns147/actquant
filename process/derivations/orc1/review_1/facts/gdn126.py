"""E-0126 p1 gdn126: the GDN + GGA+PW state step of engine98x (gdn98x `cls1`: _p1x + _p2x per bit class) FUSED into one launch per class,
one program per (row, head), plus a new class for fp32 heads (plan width 32).
_stx (BC = bit class, constexpr; grid = rows x heads of the class):
  * queue terms A p_j, R_j = fp8(A p_j), c_j, r_0 computed ONCE per (row, head) (cls1 computed them in each of the 4 column-block programs),
    with the same [M, K] expressions as _p1x;
  * pass 1 runs over the 4 column blocks of 32 inside the program (same [K, 32] block expressions as _p1x);
  * 4/6/8-bit heads: O' blocks go to the scratch X (the same fp32 block engine98x uses) and the row sums are accumulated in registers in
    _p2x's order (PS_0 + PS_1 + PS_2 + PS_3); after a barrier the row factor is formed and the blocks are re-read (L2-hot, written by
    this program) and encoded with _enc_c (= _p2x);  no PS buffer, no second launch;
  * 2-bit heads: one-pass encode per block (= cls1 ONE); fp16 pivots: fp16 of the GDN state (= _p1x);
  * CHK = 1 (oracle runs only): 2-bit heads also write their O' block to X, so X holds the pre-encode O' of every quantized head;
  * queue shift at the end (after a barrier; = _p2x QSH) for every class < 32;
  * BC = 32 (new): fp32 heads, state stored uncompressed as fp32 in the aux row (AUX32 = aux viewed as fp32; offsets even), plain GDN step
    S <- a S; delta = (v - S^T k) beta; S <- S + k delta^T; o = S^T q (no queue terms: those heads' queue entries are never written,
    so they stay zero from join = vLLM s32_118's fp32 heads, whose codec copies run as pivots with zero-scale entries). No codec work.
Expected: bitwise equal to cls1 (_p1x / _p2x ONE) on every stored byte and o (same expressions, same block shapes, same num_warps); tested
by bench126 'eq', not assumed."""
import torch
import triton
import triton.language as tl
from gdn98k import _fp8, _half
from gdn98x import _dec_c, _enc_c, _codes_c


@triton.jit
def _enc_d(x, w, rfv, CODES, AUX, cbase, abase, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, BC: tl.constexpr,
           FD: tl.constexpr):
    """gdn98x._enc_c (BC != 0 branch, same lines) with FD = 1: the three per-element IEEE divisions (x / r, y0 / c0, y0 / c) become
    products with the correctly rounded reciprocal of the row / column factor (one division per row or column). NOT bitwise: a product
    with a rounded reciprocal can differ from the quotient by 1 ulp, which moves a code only when y lands within 1 ulp of a rounding edge."""
    qmax: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    ww = (w * w)[:, None]
    if BC == 2:
        ax = tl.abs(x)
        mg = tl.sum(ax, 1) * (1.0 / 32)
        rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w)))
        rr = rg[:, None]
    else:
        rr = rfv[:, None]
    if FD:
        y0 = x * tl.div_rn(1.0, rr)
    else:
        y0 = tl.div_rn(x, rr)
    c0 = _half(tl.div_rn(tl.max(tl.abs(y0), 0), qmax))
    if FD:
        z = _codes_c(y0 * tl.div_rn(1.0, c0)[None, :], BC, qmax)
    else:
        z = _codes_c(tl.div_rn(y0, c0[None, :]), BC, qmax)
    vq = rr * z
    num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
    c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
    if FD:
        z = _codes_c(y0 * tl.div_rn(1.0, c)[None, :], BC, qmax)
    else:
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
def _stx(Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, HL, Wt, scale,
         H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
         L2: tl.constexpr, CB: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, QSH: tl.constexpr = 1, CHK: tl.constexpr = 0, FQ: tl.constexpr = 0, FD: tl.constexpr = 0):
    """one launch per bit class (grid rows x NC heads of class BC, head list HL)."""
    i = tl.program_id(0)
    r = i // NC; h = tl.load(HL + i % NC)
    _head(r, h, Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, Wt, scale, H, HK, REP, K, V, M, L2, CB, BC, QSH, CHK, FQ, FD)


@triton.jit
def _sta(Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, Wt, scale,
         H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
         L2: tl.constexpr, CB: tl.constexpr, HAS: tl.constexpr, CHK: tl.constexpr = 0, FQ: tl.constexpr = 0, FD: tl.constexpr = 0):
    """ALL classes in one launch (grid rows x H, program = (row, head), class read from META and dispatched to the constexpr body;
    HAS = bit mask of the classes present: 1 = 2, 2 = 4, 4 = 6, 8 = 8, 16 = 16, 32 = 32)."""
    i = tl.program_id(0)
    r = i // H; h = i % H
    b = tl.load(META + h * 4)
    if HAS & 1:
        if b == 2:
            _head(r, h, Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, Wt, scale, H, HK, REP, K, V, M, L2, CB, 2, 1, CHK, FQ, FD)
    if HAS & 2:
        if b == 4:
            _head(r, h, Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, Wt, scale, H, HK, REP, K, V, M, L2, CB, 4, 1, CHK, FQ, FD)
    if HAS & 4:
        if b == 6:
            _head(r, h, Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, Wt, scale, H, HK, REP, K, V, M, L2, CB, 6, 1, CHK, FQ, FD)
    if HAS & 8:
        if b == 8:
            _head(r, h, Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, Wt, scale, H, HK, REP, K, V, M, L2, CB, 8, 1, CHK, FQ, FD)
    if HAS & 16:
        if b == 16:
            _head(r, h, Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, Wt, scale, H, HK, REP, K, V, M, L2, CB, 16, 1, CHK, FQ, FD)
    if HAS & 32:
        if b == 32:
            _head(r, h, Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, Wt, scale, H, HK, REP, K, V, M, L2, CB, 32, 1, CHK, FQ, FD)


@triton.jit
def _head(r, h, Qp, Kp, Vp, Gp, Bp, O, META, CODES, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, Wt, scale,
          H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
          L2: tl.constexpr, CB: tl.constexpr, BC: tl.constexpr, QSH: tl.constexpr, CHK: tl.constexpr, FQ: tl.constexpr, FD: tl.constexpr):
    pid = r * H + h
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    bk = beta * k
    if BC == 32:
        a32 = abase // 2
        for cb in range(0, V // CB):
            cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
            s = tl.load(AUX32 + a32 + off2)
            v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
            st = s * a
            kv = tl.sum(st * k[:, None], 0)
            delta = (v_ - kv) * beta
            st = st + k[:, None] * delta[None, :]
            o = tl.sum(st * q[:, None], 0)
            tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
            tl.store(AUX32 + a32 + off2, st)
    else:
        jj = tl.arange(0, M); qr = (r * M + jj) * H + h
        P = tl.load(QP + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
        Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
        Rc, Rs = _fp8(Ap, 1)
        Rv = Rc.to(tl.float32) * Rs[:, None]
        cj = tl.sum((Rv - Ap) * q[None, :], 1)
        r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
        if FQ and BC != 16:
            pk = tl.sum(k[None, :] * P, 1); pq = tl.sum(q[None, :] * P, 1); kq = tl.sum(k * q, 0)
        if BC != 16 and BC != 2:
            w = tl.load(Wt + h * K + kk)
            rs = tl.zeros([K], tl.float32)
        for cb in range(0, V // CB):
            cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
            x = _dec_c(CODES, AUX, cbase, abase, BC, kk, cc_, cb, K, V, CB, BC, 1)
            v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
            Vb = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None]
            t = tl.sum(k[:, None] * x, 0)
            if FQ and BC != 16:
                # S = O + sum_j p_j v_j^T is never formed: S^T k = O^T k + sum_j (p_j . k) v_j, S^T q likewise; o = a S^T q + delta (k . q)
                kv = a * (t + tl.sum(pk[:, None] * Vb, 0))
                delta = (v_ - kv) * beta
                o = a * (tl.sum(q[:, None] * x, 0) + tl.sum(pq[:, None] * Vb, 0)) + delta * kq
            else:
                s = x
                for j in tl.static_range(M):
                    qi = (r * M + j) * H + h
                    p = tl.load(QP + qi * K + kk).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qi)
                    vj = tl.load(QV + qi * V + cc_).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qi)
                    s = s + p[:, None] * vj[None, :]
                st = s * a
                kv = tl.sum(st * k[:, None], 0)
                delta = (v_ - kv) * beta
                st = st + k[:, None] * delta[None, :]
                o = tl.sum(st * q[:, None], 0)
            dl = tl.sum(cj[:, None] * Vb, 0)
            o = o.to(tl.bfloat16).to(tl.float32) + dl
            om = a * (x - bk[:, None] * t[None, :])
            v0 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0)
            om = om + r0[:, None] * v0[None, :]
            tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
            if BC == 16:
                tl.store(AUX + abase + off2, st.to(tl.float16))
            elif BC == 2:
                if CHK:
                    tl.store(X + xbase + off2, om)
                _enc_d(om, tl.load(Wt + h * K + kk), om, CODES, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, FD)
            else:
                tl.store(X + xbase + off2, om)
                rs = rs + tl.sum(tl.abs(om), 1)
        if BC != 16 and BC != 2:
            tl.debug_barrier()
            rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
            for cb in range(0, V // CB):
                cc_ = cb * CB + tl.arange(0, CB)
                om = tl.load(X + xbase + kk[:, None] * V + cc_[None, :])
                _enc_d(om, w, rfv, CODES, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, FD)
        if QSH:
            vall = tl.arange(0, V)
            Vc = tl.load(QV + qr[:, None] * V + vall[None, :]); Vs = tl.load(QVS + qr)
            pc, ps = _fp8(beta * k, 0)
            vc, vs = _fp8(tl.load(Vp + pid * V + vall).to(tl.float32), 0)
            live = 0.0 if BC == 16 else 1.0
            tl.debug_barrier()
            sm = (jj >= 1)
            qs = (r * M + jj - 1) * H + h
            tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
            tl.store(QPS + qs, Rs, mask=sm)
            tl.store(QV + qs[:, None] * V + vall[None, :], Vc, mask=sm[:, None] & (vall[None, :] < V))
            tl.store(QVS + qs, Vs, mask=sm)
            ql = (r * M + M - 1) * H + h
            tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps * live)
            tl.store(QV + ql * V + vall, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs * live)


HASBIT = {2: 1, 3: 64, 4: 2, 6: 4, 8: 8, 16: 16, 32: 32}


def step(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, NW=4, only=None, chk=False, fq=0, fd=0, one=0):
    """one GDN layer call: one _stx launch per bit class (one = 0) or one _sta launch for all classes (one = 1).
    cls = [(class, int32 head list)]; X = fp32 scratch >= m * Hh * DK * DV."""
    a32 = d['aux'].view(torch.float32)
    if one and only is None:
        has = sum(HASBIT[c] for c, _ in cls)
        _sta[(m * Hh,)](qc, kc, vc, gc, bc, o, L.meta, d['codes'], d['aux'], a32, L.NB, L.NA, d['qp'], d['qps'], d['qv'], d['qvs'], X, L.w, DK ** -0.5,
                        H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=l2, CB=32, HAS=has, CHK=int(chk), FQ=fq, FD=fd, num_warps=NW, enable_fp_fusion=False)
        return o
    for c, hl in cls:
        if only is not None and c != only: continue
        nc = hl.numel()
        _stx[(m * nc,)](qc, kc, vc, gc, bc, o, L.meta, d['codes'], d['aux'], a32, L.NB, L.NA, d['qp'], d['qps'], d['qv'], d['qvs'], X, hl, L.w, DK ** -0.5,
                        H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=l2, CB=32, NC=nc, BC=c, CHK=int(chk), FQ=fq, FD=fd, num_warps=NW, enable_fp_fusion=False)
    return o


class Lay:
    """state98f.Layout extended with width 32 (fp32 head: no codes, 2 K V fp16 slots of aux = K V fp32; offsets stay even)."""
    def __init__(s, bits, w, dev, KD=128, VD=128):
        s.bits = [int(b) for b in (bits.tolist() if hasattr(bits, 'tolist') else bits)]; s.H = len(s.bits); meta = []; co = ao = 0; s.heads = []; n2 = 0
        for b in s.bits:
            nb = 0 if b >= 16 else KD * VD * b // 8
            na = 2 * KD * VD if b == 32 else KD * VD if b == 16 else (KD * VD // 32 if b == 2 else KD) + VD
            meta.append([b, co, ao, n2 if b == 2 else -1]); s.heads.append((b, co, ao, nb, na)); co += nb; ao += na; n2 += b == 2
        assert ao % 2 == 0
        s.n2 = n2
        s.idx2 = torch.tensor([h for h, b in enumerate(s.bits) if b == 2], dtype=torch.long, device=dev)
        s.wb = w.to(dev)[None, :, :, None]
        s.NB, s.NA = max(co, 1), ao
        s.meta = torch.tensor(meta, dtype=torch.int32, device=dev)
        s.w = w.to(dev).float().contiguous()
        s.xcls = [(c, torch.tensor([h for h, b in enumerate(s.bits) if b == c], dtype=torch.int32, device=dev)) for c in sorted(set(s.bits))]
