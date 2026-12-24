"""mix70tk.py (step 70, size-matched): the one new kernel of mix70t.py. The deployed kernels run the TWIN X_t (= the stored codec state of the row, e = +1) untouched; this kernel carries D = X - X_t in the freed rows (MODE 0):
  X' - X_t' = law(X) + e R_t - (law(X_t) + R_t) = law(D) + (e - 1) R_t,   R_t = codec(X_t) - law(X_t)      (the law is linear in X)
Matrix part D32. Queue item j of D = DA_j vh_j' + DB_j DV_j', vh = the stored FP8 value vector of the twin, DV = vh - v: exact for the rank-2 residual of a new item, ph vh' - bk v' = (ph - bk) vh' + bk DV'.
Afterwards an item goes through H and gains (e - 1) (fp8(H p_j) - H p_j) vh_j'. The read of the row becomes  o_t + q (H D) + (e - 1) x the deployed read correction of the re-rounded queue.
e = 1 at every write: D stays exactly 0 and the output is the twin's own word.
Inputs of the write: Yt = M_t before, COD = M_t' after, QP0.. = the twin's queue before, QP1.. after (shifted, new item in slot 7).  ST: see NAMES; R = matrix part of R_t, M = M_t, W = A + E - M_t"""
import torch
import triton
import triton.language as tl
from gdn98k import _fp8

M_ = 8; NR = 512
NAMES = ('writes', 'R2', 'M2', 'R_over_M', 'W2', 'cos_R_M', 'cos2_R_M', 'cos_R_W', 'lag1_cos', 'lag1_dot', 'r2', 'lag1_pairs', 'sum_e', 'lag1_cos_applied', 'last_e', 'D_over_M', 'D_over_M_last', 'queue_R2'); NS = len(NAMES)


@triton.jit
def _dev70(D32, Yt, COD, Qp, Kp, Vp, Gp, Bp, O, QP0, QPS0, QV0, QVS0, QP1, QPS1, QV1, QVS1, DA, DB, DV, LA, SG, ST, RP, MODE, scale,
           H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, L2: tl.constexpr, NS_: tl.constexpr):
    pid = tl.program_id(0); r = pid // H; h = pid % H; kk = tl.arange(0, K); vv = tl.arange(0, V); jj = tl.arange(0, M); xb = pid.to(tl.int64) * K * V; hk = r * HK + h // REP
    free = tl.load(MODE + r) == 0; NBK = tl.where(free, V // 32, 0); e = tl.load(SG + pid); e1 = e - 1.0
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    g = tl.exp(tl.load(Gp + pid).to(tl.float32)); bk = tl.load(Bp + pid).to(tl.float32) * k
    la = tl.load(LA + h * 3); lb = tl.load(LA + h * 3 + 1); lc = tl.load(LA + h * 3 + 2)
    qr = (r * M + jj) * H + h; qs = (r * M + tl.maximum(jj - 1, 0)) * H + h; ql = (r * M + M - 1) * H + h
    P = tl.load(QP0 + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS0 + qr)[:, None]
    A = tl.load(DA + qr[:, None] * K + kk[None, :]); B = tl.load(DB + qr[:, None] * K + kk[None, :])
    HP = g * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None]); HA = g * (A - bk[None, :] * tl.sum(k[None, :] * A, 1)[:, None]); HB = g * (B - bk[None, :] * tl.sum(k[None, :] * B, 1)[:, None])
    Rc, Rs = _fp8(HP, 1)
    S1 = tl.load(QP1 + qs[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS1 + qs)[:, None]
    dp = tl.where(jj[:, None] == 0, Rc.to(tl.float32) * Rs[:, None], S1) - HP      # items 1 .. 7: the words the deployed kernel stored; item 0 leaves the queue and is not stored
    cp = e1 * tl.sum(dp * q[None, :], 1) + tl.sum(HA * q[None, :], 1); cb_ = tl.sum(HB * q[None, :], 1)
    p1 = tl.sum(tl.where(jj[:, None] == 0, HP, 0.0), 0); a1 = tl.sum(tl.where(jj[:, None] == 0, HA, 0.0), 0); b1 = tl.sum(tl.where(jj[:, None] == 0, HB, 0.0), 0)
    r2 = tl.zeros([K], tl.float32); m2 = tl.zeros([K], tl.float32); w2 = tl.zeros([K], tl.float32); rm = tl.zeros([K], tl.float32); rw = tl.zeros([K], tl.float32); d2 = tl.zeros([K], tl.float32)
    q2 = tl.zeros([K], tl.float32); q1 = tl.zeros([K], tl.float32); qq = tl.zeros([K], tl.float32)
    for cb in range(0, NBK):
        jc = tl.arange(0, 32); cc_ = cb * 32 + jc; off = kk[:, None] * V + cc_[None, :]
        d = tl.load(D32 + xb + off); m = tl.load(Yt + xb + off); y = tl.load(COD + xb + off)
        Vb = tl.load(QV0 + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS0 + qr)[:, None]; Vd = tl.load(DV + qr[:, None] * V + cc_[None, :])
        v1 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0); z1 = tl.sum(tl.where(jj[:, None] == 0, Vd, 0.0), 0)
        am = g * (m - bk[:, None] * tl.sum(k[:, None] * m, 0)[None, :]); ex = p1[:, None] * v1[None, :]
        R = y - (am + ex + la * m + lb * (am - m) + lc * ex); W = am + ex - m
        ad = g * (d - bk[:, None] * tl.sum(k[:, None] * d, 0)[None, :]); ed = a1[:, None] * v1[None, :] + b1[:, None] * z1[None, :]
        tl.store(D32 + xb + off, ad + ed + la * d + lb * (ad - d) + lc * ed + e1 * R)
        o = tl.load(O + pid * V + cc_).to(tl.float32) + (tl.sum(q[:, None] * ad, 0) + tl.sum(cp[:, None] * Vb, 0) + tl.sum(cb_[:, None] * Vd, 0))
        tl.store(O + pid * V + cc_, o.to(tl.bfloat16))
        r2 += tl.sum(R * R, 1); m2 += tl.sum(m * m, 1); w2 += tl.sum(W * W, 1); rm += tl.sum(R * m, 1); rw += tl.sum(R * W, 1); d2 += tl.sum(d * d, 1)
        x = tl.sum(tl.where(jc[None, :] == ((kk * 11 + cb * 7) % 32)[:, None], R, 0.0), 1)
        pp = RP + (pid * V // 32 + cb) * K + kk; z = tl.load(pp); tl.store(pp, x)
        q2 += x * x; q1 += z * z; qq += x * z
    # queue of D: shift, residuals of items 1 .. 7, new item
    Va = tl.load(DV + qr[:, None] * V + vv[None, :]); Vq = tl.load(QV0 + qr[:, None] * V + vv[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS0 + qr)[:, None]
    ph = tl.load(QP1 + ql * K + kk).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS1 + ql); vh = tl.load(QV1 + ql * V + vv).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS1 + ql)
    An = HA + e1 * dp; an = e1 * (ph - bk); bn = e1 * bk; vn = vh - tl.load(Vp + pid * V + vv).to(tl.float32)
    qe = tl.sum(tl.sum(dp * dp, 1) * tl.sum(Vq * Vq, 1), 0)
    tl.debug_barrier()
    sm = (jj >= 1) & free; qw = (r * M + jj - 1) * H + h
    tl.store(DA + qw[:, None] * K + kk[None, :], An, mask=sm[:, None] & (kk[None, :] < K)); tl.store(DB + qw[:, None] * K + kk[None, :], HB, mask=sm[:, None] & (kk[None, :] < K)); tl.store(DV + qw[:, None] * V + vv[None, :], Va, mask=sm[:, None] & (vv[None, :] < V))
    tl.store(DA + ql * K + kk, an, mask=free & (kk < K)); tl.store(DB + ql * K + kk, bn, mask=free & (kk < K)); tl.store(DV + ql * V + vv, vn, mask=free & (vv < V))
    R2 = tl.sum(r2, 0); M2 = tl.sum(m2, 0); W2 = tl.sum(w2, 0); RM = tl.sum(rm, 0); RW = tl.sum(rw, 0); D2 = tl.sum(d2, 0); Q2 = tl.sum(q2, 0); Q1 = tl.sum(q1, 0); QQ = tl.sum(qq, 0); f = tl.where(free, 1.0, 0.0); sq = tl.sqrt(tl.maximum(R2, 1e-30)); mq = tl.sqrt(tl.maximum(M2, 1e-30))
    c = RM / sq / mq; l1 = QQ / tl.sqrt(tl.maximum(Q2, 1e-30)) / tl.sqrt(tl.maximum(Q1, 1e-30)); b = ST + pid * NS_
    tl.store(b, tl.load(b) + f); tl.store(b + 1, tl.load(b + 1) + R2); tl.store(b + 2, tl.load(b + 2) + M2); tl.store(b + 3, tl.load(b + 3) + f * tl.sqrt(R2) / mq); tl.store(b + 4, tl.load(b + 4) + W2)
    tl.store(b + 5, tl.load(b + 5) + f * c); tl.store(b + 6, tl.load(b + 6) + f * c * c); tl.store(b + 7, tl.load(b + 7) + f * RW / sq / tl.sqrt(tl.maximum(W2, 1e-30))); tl.store(b + 8, tl.load(b + 8) + f * l1); tl.store(b + 9, tl.load(b + 9) + QQ)
    tl.store(b + 10, tl.load(b + 10) + Q2); tl.store(b + 11, tl.load(b + 11) + tl.where(free & (Q1 > 0), 1.0, 0.0)); tl.store(b + 12, tl.load(b + 12) + f * e); tl.store(b + 13, tl.load(b + 13) + f * l1 * e * tl.load(b + 14)); tl.store(b + 14, tl.where(free, e, tl.load(b + 14)))
    dm = tl.sqrt(D2) / mq; tl.store(b + 15, tl.load(b + 15) + f * dm); tl.store(b + 16, tl.where(free, dm, tl.load(b + 16))); tl.store(b + 17, tl.load(b + 17) + f * qe)


def dev70_launch(L, d, old, b, Yt, COD, inp, o, la, mode, l2, Hk, K=128, V=128):
    """b: D [m, H, K, V] (the slab), A, B [m, 8, H, K], DV [m, 8, H, V], s [m, H], ST [m, H, NS], RP; old = the twin's queue before the write; d = the twin after it"""
    m = mode.shape[0]; H = L.H; q, k, v, g, be = inp; assert b['D'].shape == (m, H, K, V) == Yt.shape == COD.shape and b['A'].shape == (m, M_, H, K) and b['ST'].shape == (m, H, NS) and la.is_contiguous() and all(t.is_contiguous() for t in b.values())
    n = ('qp', 'qps', 'qv', 'qvs'); return (m * H,), (b['D'], Yt, COD, q, k, v, g, be, o, *(old[x] for x in n), *(d[x] for x in n), b['A'], b['B'], b['DV'], la, b['s'], b['ST'], b['RP'], mode, K ** -0.5), dict(H=H, HK=Hk, REP=H // Hk, K=K, V=V, M=M_, L2=bool(l2), NS_=NS, num_warps=4, enable_fp_fusion=False)
