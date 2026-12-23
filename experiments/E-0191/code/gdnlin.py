"""gdnlin.py: the linear law of lin191.law() inside ONE kernel pass: the exact (BC 32) branch of gdn126s._sts (same operations and output) and, on the same loaded state, S' = S_kernel + s S_before + L R'; the exact side queue P, V [n*H, 8, 128] is shifted in the same program. Rows with MODE != 0 are not touched"""
import torch, triton, triton.language as tl

@triton.jit
def _lin(Qp, Kp, Vp, Gp, Bp, O, F, PQ, VQ, CA, CB_, CC, MODE, scale, H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, L2: tl.constexpr, CB: tl.constexpr):
    pid = tl.program_id(0); r = pid // H; h = pid % H; kk = tl.arange(0, K); jj = tl.arange(0, M); vv = tl.arange(0, V)
    if tl.load(MODE + r) == 0:
        hk = r * HK + h // REP; xb = pid.to(tl.int64) * K * V; qb = pid.to(tl.int64) * M
        q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
        if L2:
            q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
        q = q * scale
        a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32); bk = beta * k
        la = tl.load(CA + h); lb = tl.load(CB_ + h); lc = tl.load(CC + h); s_ = la - lb + lb * a
        P = tl.load(PQ + (qb + jj)[:, None] * K + kk[None, :]); kP = tl.sum(P * k[None, :], 1); Ph = a * (P - kP[:, None] * bk[None, :])
        P0 = tl.sum(tl.where(jj[:, None] == 0, Ph, 0.0), 0) * lc
        for cb in range(0, V // CB):
            cc = cb * CB + tl.arange(0, CB); off = kk[:, None] * V + cc[None, :]
            s = tl.load(F + xb + off); v = tl.load(Vp + pid * V + cc).to(tl.float32); Vb = tl.load(VQ + (qb + jj)[:, None] * V + cc[None, :])
            st = s * a; kv = tl.sum(st * k[:, None], 0); delta = (v - kv) * beta; st = st + k[:, None] * delta[None, :]
            o = tl.sum(st * q[:, None], 0); tl.store(O + pid * V + cc, o.to(tl.bfloat16))
            t = tl.sum(s * k[:, None], 0) - tl.sum(kP[:, None] * Vb, 0)
            m = s
            for j in tl.static_range(M):
                m = m - tl.load(PQ + (qb + j) * K + kk)[:, None] * tl.load(VQ + (qb + j) * V + cc)[None, :]
            v0 = tl.sum(tl.where(jj[:, None] == 0, Vb, 0.0), 0)
            st = st + s_ * m - (lb * a) * bk[:, None] * t[None, :] + P0[:, None] * v0[None, :]
            tl.store(F + xb + off, st)
        Vn = tl.load(VQ + (qb + jj)[:, None] * V + vv[None, :]); vn = tl.load(Vp + pid * V + vv).to(tl.float32)
        tl.debug_barrier()
        sm = (jj >= 1)[:, None]
        tl.store(PQ + (qb + jj - 1)[:, None] * K + kk[None, :], Ph, mask=sm & (kk[None, :] < K)); tl.store(VQ + (qb + jj - 1)[:, None] * V + vv[None, :], Vn, mask=sm & (vv[None, :] < V))
        tl.debug_barrier()
        tl.store(PQ + (qb + M - 1) * K + kk, bk); tl.store(VQ + (qb + M - 1) * V + vv, vn)

def step(qc, kc, vc, gc, bc, o, f, P, V, a, b, c, mode, l2, H, HK, DK=128, DV=128):
    n = mode.shape[0]; assert f.is_contiguous() and P.is_contiguous() and V.is_contiguous() and f.shape == (n, H, DK, DV)
    _lin[(n * H,)](qc, kc, vc, gc, bc, o, f, P, V, a, b, c, mode, DK ** -0.5, H=H, HK=HK, REP=H // HK, K=DK, V=DV, M=8, L2=int(bool(l2)), CB=32, num_warps=4, enable_fp_fusion=False)
