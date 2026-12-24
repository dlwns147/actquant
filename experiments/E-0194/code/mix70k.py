"""mix70k.py (step 70): the two new kernels of mix70.py; gdn126s, cmp191k and gdn190r are imported, not edited. Both run only the rows of MODE == 0 (freed row x layer pairs).
  _sts70  = gdn126s._sts, the branch the engine runs (FQ 1, FD = DX = RC = SP = 0, CHK 1, WP by class), statement by statement, with ONE change of input: M0 comes from the FP32 slab M32 and the queue from
            FP32 PF, VF instead of the stored codes. Read, T = A M0 + fp8(H p_1) v_1', fit of the scales, codes and aux go where the deployed kernel puts them (X = T).
            LAYOUT: Triton chooses the thread layout of a tile, so the order of its sums, from the type of the load; an FP32 load gives another order than the packed codes and FP8 bytes, thus other last bits.
            The FP32 inputs are therefore selected against the deployed load under a flag that is never true (queue, 2-bit M0) or read at opaque addresses (M0, other widths); 'mix70.py compile' compares all sums of the two compiled kernels.
            Queue, factor by factor:  p' = H p + s (fp8(H p) - H p);  new p' = bk + s (fp8(bk) - bk), v' = v + s (fp8(v) - v). The read carries s x the deployed correction for the re-rounded queue.
            EX keeps the exact H p_1 and v_1 for the law; QE += sum_j |fp8(H p_j) - H p_j|^2 |v_j|^2.
  _mix70  M' = law + s (cod - law);  law = A + E + a M0 + b (A - M0) + c E (lin191.py), cod = Y = the decode of the codes just written. s = 1 takes cod itself, so no rounding of law + (cod - law) enters
ST [MF, H, NS], sums over the writes, R = cod - law (matrix part, before the sign), W = A + E - M0: see NAMES. r = 512 fixed elements of R (one per key row and 32-column block), RP = r of the write before"""
import torch
import triton
import triton.language as tl
from gdn98k import _fp8, _half
from gdn126s import _dec, _enc

M_ = 8; NR = 512
NAMES = ('writes', 'R2', 'M2', 'R_over_M', 'W2', 'cos_R_M', 'cos2_R_M', 'cos_R_W', 'lag1_cos', 'lag1_dot', 'r2', 'lag1_pairs', 'sum_s', 'lag1_cos_applied', 'last_s'); NS = len(NAMES)


@triton.jit
def _sts70(Qp, Kp, Vp, Gp, Bp, O, META, CODES, C32, AUX, M32, NB, NA, QP, QPS, QV, QVS, PF, VF, SG, EX, QE, X, HL, Wt, MODE, scale, TT, LY,
           H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, L2: tl.constexpr, CB: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr, DM: tl.constexpr):
    i = tl.program_id(0)
    r = i // NC; h = tl.load(HL + i % NC)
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
    te = tl.load(TT + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    free = tl.load(MODE + r) == 0; sg = tl.load(SG + pid)
    NBK = tl.where(free, V // CB, 0)
    jj = tl.arange(0, M); qr = (r * M + jj) * H + h
    no = tl.load(MODE + r) < 0      # never true (modes are 0 .. 3), unknown to the compiler: see LAYOUT
    P = tl.where(no, tl.load(QP + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None], tl.load(PF + qr[:, None] * K + kk[None, :]))
    Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
    Rc, Rs = _fp8(Ap, 1)
    Rv = Rc.to(tl.float32) * Rs[:, None]
    cj = tl.sum((Rv - Ap) * q[None, :], 1)
    r0 = tl.sum(tl.where(jj[:, None] == 0, Rv, 0.0), 0)
    pk = tl.sum(k[None, :] * P, 1); pq = tl.sum(q[None, :] * P, 1); kq = tl.sum(k * q, 0)
    if BC != 2:
        w = tl.load(Wt + h * K + kk)
        rs = tl.zeros([K], tl.float32)
    for cb in range(0, NBK):
        cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
        if BC == 2:
            x = tl.load(M32 + xbase + off2)
            x = tl.where(no, _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, WP, DM, te - 1, te, kbase), x)
        else:
            x = tl.trans(tl.load(M32 + xbase + ((kk[None, :] * V + cc_[:, None]) ^ no.to(tl.int32))))      # xor 0 hides that the addresses are contiguous; this and the transpose give the layout of the unpacked codes
        v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
        Vb = tl.where(no, tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None], tl.load(VF + qr[:, None] * V + cc_[None, :]))
        t = tl.sum(k[:, None] * x, 0)
        kv = a * (t + tl.sum(pk[:, None] * Vb, 0))
        delta = (v_ - kv) * beta
        o = a * (tl.sum(q[:, None] * x, 0) + tl.sum(pq[:, None] * Vb, 0)) + delta * kq
        dl = tl.sum(cj[:, None] * Vb, 0)
        o = o.to(tl.bfloat16).to(tl.float32) + sg * dl
        om = a * (x - bk[:, None] * t[None, :])
        v0 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0)
        om = om + r0[:, None] * v0[None, :]
        tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
        tl.store(X + xbase + off2, om)
        if BC == 2:
            _enc(om, tl.load(Wt + h * K + kk), om, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, 0, 0, WP, 0, DM, te, te, kbase)
        else:
            rs = rs + tl.sum(tl.abs(om), 1)
    if BC != 2:
        tl.debug_barrier()
        rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
        for cb in range(0, NBK):
            cc_ = cb * CB + tl.arange(0, CB)
            om2 = tl.load(X + xbase + kk[:, None] * V + cc_[None, :])
            _enc(om2, w, rfv, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, 0, 0, WP, 0)
    vall = tl.arange(0, V)
    Vc = tl.load(VF + qr[:, None] * V + vall[None, :])
    pc, ps = _fp8(beta * k, 0)
    vx = tl.load(Vp + pid * V + vall).to(tl.float32)
    vc, vs = _fp8(vx, 0)
    ph = pc.to(tl.float32) * ps; vh = vc.to(tl.float32) * vs
    one = sg == 1.0
    Pn = tl.where(one, Rv, Ap + sg * (Rv - Ap)); pn = tl.where(one, ph, bk + sg * (ph - bk)); vn = tl.where(one, vh, vx + sg * (vh - vx))
    qe = tl.sum(tl.sum((Rv - Ap) * (Rv - Ap), 1) * tl.sum(Vc * Vc, 1), 0)
    a0 = tl.sum(tl.where(jj[:, None] == 0, Ap, 0.0), 0); w0 = tl.sum(tl.where(jj[:, None] == 0, Vc, 0.0), 0)
    tl.debug_barrier()
    tl.store(EX + pid * (K + V) + kk, a0, mask=free & (kk < K)); tl.store(EX + pid * (K + V) + K + vall, w0, mask=free & (vall < V))
    tl.store(QE + pid, tl.load(QE + pid) + tl.where(free, qe, 0.0))
    sm = (jj >= 1) & free
    qs = (r * M + jj - 1) * H + h
    tl.store(PF + qs[:, None] * K + kk[None, :], Pn, mask=sm[:, None] & (kk[None, :] < K))
    tl.store(VF + qs[:, None] * V + vall[None, :], Vc, mask=sm[:, None] & (vall[None, :] < V))
    ql = (r * M + M - 1) * H + h
    tl.store(PF + ql * K + kk, pn, mask=free & (kk < K)); tl.store(VF + ql * V + vall, vn, mask=free & (vall < V))


@triton.jit
def _mix70(M32, Y, Kp, Gp, Bp, EX, LA, SG, ST, RP, MODE, H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, L2: tl.constexpr, NS_: tl.constexpr):
    pid = tl.program_id(0); r = pid // H; h = pid % H; kk = tl.arange(0, K); xb = pid.to(tl.int64) * K * V
    free = tl.load(MODE + r) == 0; NBK = tl.where(free, V // 32, 0); s = tl.load(SG + pid)
    k = tl.load(Kp + (r * HK + h // REP) * K + kk).to(tl.float32)
    if L2:
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    g = tl.exp(tl.load(Gp + pid).to(tl.float32)); bk = tl.load(Bp + pid).to(tl.float32) * k
    la = tl.load(LA + h * 3); lb = tl.load(LA + h * 3 + 1); lc = tl.load(LA + h * 3 + 2)
    p1 = tl.load(EX + pid * (K + V) + kk)
    r2 = tl.zeros([K], tl.float32); m2 = tl.zeros([K], tl.float32); w2 = tl.zeros([K], tl.float32); rm = tl.zeros([K], tl.float32); rw = tl.zeros([K], tl.float32)
    q2 = tl.zeros([K], tl.float32); q1 = tl.zeros([K], tl.float32); qq = tl.zeros([K], tl.float32)
    for cb in range(0, NBK):
        jc = tl.arange(0, 32); cc_ = cb * 32 + jc; off = kk[:, None] * V + cc_[None, :]
        m = tl.load(M32 + xb + off); y = tl.load(Y + xb + off); v1 = tl.load(EX + pid * (K + V) + K + cc_)
        t = tl.sum(k[:, None] * m, 0)
        am = g * (m - bk[:, None] * t[None, :]); e = p1[:, None] * v1[None, :]
        law = am + e + la * m + lb * (am - m) + lc * e
        R = y - law; W = am + e - m
        tl.store(M32 + xb + off, tl.where(s == 1.0, y, law + s * R))
        r2 += tl.sum(R * R, 1); m2 += tl.sum(m * m, 1); w2 += tl.sum(W * W, 1); rm += tl.sum(R * m, 1); rw += tl.sum(R * W, 1)
        x = tl.sum(tl.where(jc[None, :] == ((kk * 11 + cb * 7) % 32)[:, None], R, 0.0), 1)
        pp = RP + (pid * V // 32 + cb) * K + kk; z = tl.load(pp); tl.store(pp, x)
        q2 += x * x; q1 += z * z; qq += x * z
    R2 = tl.sum(r2, 0); M2 = tl.sum(m2, 0); W2 = tl.sum(w2, 0); RM = tl.sum(rm, 0); RW = tl.sum(rw, 0); Q2 = tl.sum(q2, 0); Q1 = tl.sum(q1, 0); QQ = tl.sum(qq, 0); f = tl.where(free, 1.0, 0.0)
    c = RM / tl.sqrt(tl.maximum(R2, 1e-30)) / tl.sqrt(tl.maximum(M2, 1e-30)); l1 = QQ / tl.sqrt(tl.maximum(Q2, 1e-30)) / tl.sqrt(tl.maximum(Q1, 1e-30)); b = ST + pid * NS_
    tl.store(b, tl.load(b) + f); tl.store(b + 1, tl.load(b + 1) + R2); tl.store(b + 2, tl.load(b + 2) + M2); tl.store(b + 3, tl.load(b + 3) + f * tl.sqrt(R2) / tl.sqrt(tl.maximum(M2, 1e-30)))
    tl.store(b + 4, tl.load(b + 4) + W2); tl.store(b + 5, tl.load(b + 5) + f * c); tl.store(b + 6, tl.load(b + 6) + f * c * c); tl.store(b + 7, tl.load(b + 7) + f * RW / tl.sqrt(tl.maximum(R2, 1e-30)) / tl.sqrt(tl.maximum(W2, 1e-30)))
    tl.store(b + 8, tl.load(b + 8) + f * l1); tl.store(b + 9, tl.load(b + 9) + QQ); tl.store(b + 10, tl.load(b + 10) + Q2); tl.store(b + 11, tl.load(b + 11) + tl.where(free & (Q1 > 0), 1.0, 0.0)); tl.store(b + 12, tl.load(b + 12) + f * s)
    tl.store(b + 13, tl.load(b + 13) + f * l1 * s * tl.load(b + 14)); tl.store(b + 14, tl.where(free, s, 0.0))


def sts70_launches(L, d, buf, qc, kc, vc, gc, bc, o, SS, mode, tt, ly, per, l2, Hk, K=128, V=128):
    """buf: M (slab [m, H, K, V]), P, V [m, 8, H, .], s [m, H], EX [m, H, K + V], QE [m, H]"""
    m = mode.shape[0]; H = L.H; assert L.NB % 4 == 0 and all(co % 4 == 0 for _, co, _, _, _ in L.heads) and buf['M'].shape == (m, H, K, V) and buf['P'].shape == (m, M_, H, K) and all(t.is_contiguous() for t in buf.values())
    for c, _ in L.xcls: z = per[c]; assert c in (2, 3, 4, 6, 8) and z.get('fq') == 1 and not any(z.get(n, 0) for n in ('fd', 'dx', 'rc', 'sp')), ('the deployed switches are not the ones _sts70 copies', c, z)
    return [((m * hl.numel(),), (qc, kc, vc, gc, bc, o, L.meta, d['codes'], d['codes'].view(torch.int32), d['aux'], buf['M'], L.NB, L.NA, d['qp'], d['qps'], d['qv'], d['qvs'], buf['P'], buf['V'], buf['s'], buf['EX'], buf['QE'], SS, hl, L.w, mode, K ** -0.5, tt, int(ly)),
             dict(H=H, HK=Hk, REP=H // Hk, K=K, V=V, M=M_, L2=l2, CB=32, NC=hl.numel(), BC=c, WP=per[c].get('wp', 0), DM=(1 if c == 2 else 0), num_warps=per[c].get('nw', 4), enable_fp_fusion=False)) for c, hl in L.xcls]


def mix70_launch(L, buf, Y, kc, gc, bc, la, mode, l2, Hk, K=128, V=128):
    """la [H, 3] = a, b, c; buf also ST [m, H, NS], RP [m, H, NR]"""
    m = mode.shape[0]; assert la.shape == (L.H, 3) and la.is_contiguous() and buf['ST'].shape == (m, L.H, NS)
    return (m * L.H,), (buf['M'], Y, kc, gc, bc, buf['EX'], la, buf['s'], buf['ST'], buf['RP'], mode), dict(H=L.H, HK=Hk, REP=L.H // Hk, K=K, V=V, L2=bool(l2), NS_=NS, num_warps=4, enable_fp_fusion=False)
