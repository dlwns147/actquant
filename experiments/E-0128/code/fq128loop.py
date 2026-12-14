"""E-0128 p2 (generated from fq125._fdec by gen_loop128.py): fq125 fused decode kernel with a TOKEN LOOP inside one launch: TT consecutive tokens of every (row, head)
in registers / L2, GDN step + per-head-width fake quant (GGA + PW queue) after EVERY token = decode semantics, no per-token launch."""
import torch, triton, triton.language as tl
from triton.language.extra import libdevice
from fq125 import _gga, _fp8, _row, _half, M_PW, S, _layer, _queue


@triton.jit
def _fdecT(SSM, s_n, s_h, TT, sq_t, sk_t, sv_t, sg_t, sb_t, so_t, IDX, BW, WT, Qp, Kp, Vp, sq_n, sq_h, sk_n, sk_h, sv_n, sv_h, Gp, Bp, Op, QP, QPS, QV, QVS, scale,
          H: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, FAST: tl.constexpr, DBG: tl.constexpr = 0):
    for t in range(TT):
        pid = tl.program_id(0); n = pid // H; h = pid % H
        slot = tl.load(IDX + n).to(tl.int64); ok = slot > 0
        kk = tl.arange(0, K); vv = tl.arange(0, V)
        base = tl.where(ok, slot, 0) * s_n + h * s_h
        off = kk[:, None] + vv[None, :] * K
        hk = h // REP
        q = tl.load(Qp + n * sq_n + hk * sq_h + kk).to(tl.float32); k = tl.load(Kp + n * sk_n + hk * sk_h + kk).to(tl.float32)
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
        q = q * scale
        a = tl.exp(tl.load(Gp + n * H + h)); beta = tl.load(Bp + n * H + h)
        vnew = tl.load(Vp + n * sv_n + h * sv_h + vv).to(tl.float32)
        x = tl.load(SSM + base + off, mask=ok & (off >= 0), other=0.0)
        st = x * a
        kv = tl.sum(st * k[:, None], 0)
        delta = (vnew - kv) * beta
        st = st + k[:, None] * delta[None, :]
        o = tl.sum(st * q[:, None], 0)
        op = Op + (n * H + h) * V + vv
        b = tl.load(BW + h)
        if (b == 32) | (slot <= 0):
            tl.store(SSM + base + off, st, mask=ok & (off >= 0))
            tl.store(op, o.to(tl.bfloat16))
        elif b == 16:
            tl.store(SSM + base + off, st.to(tl.float16).to(tl.float32))
            tl.store(op, o.to(tl.bfloat16))
        else:
            w = tl.load(WT + h * K + kk)
            jj = tl.arange(0, M)
            qr = (slot * M + jj) * H + h
            bk = beta * k
            Pc = tl.load(QP + qr[:, None] * K + kk[None, :])
            Vc = tl.load(QV + qr[:, None] * V + vv[None, :])
            Ps = tl.load(QPS + qr); Vs = tl.load(QVS + qr)
            P = Pc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Ps[:, None]
            Vb = Vc.to(tl.float8e4nv, bitcast=True).to(tl.float32) * Vs[:, None]
            Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
            Rc, Rs = _fp8(Ap, 1)
            Rv = Rc.to(tl.float32) * Rs[:, None]
            cj = tl.sum((Rv - Ap) * q[None, :], 1)
            dl = tl.sum(cj[:, None] * Vb, 0)
            ao = st
            if (DBG != 2) and (DBG != 3):
                for j in tl.static_range(M):
                    ao = ao - _row(Ap, jj, j)[:, None] * _row(Vb, jj, j)[None, :]
                ao = ao - bk[:, None] * vnew[None, :]
                ao = ao + _row(Rv, jj, 0)[:, None] * _row(Vb, jj, 0)[None, :]
            if (DBG == 1) or (DBG == 3):
                xs = ao
            else:
                xs = _gga(ao, w, b, K, V, FAST)
            if (DBG != 2) and (DBG != 3):
                for j in tl.static_range(1, M):
                    xs = xs + _row(Rv, jj, j)[:, None] * _row(Vb, jj, j)[None, :]
            pc, ps = _fp8(bk, 0)
            vc, vs = _fp8(vnew, 0)
            xs = xs + (pc.to(tl.float32) * ps)[:, None] * (vc.to(tl.float32) * vs)[None, :]
            tl.store(SSM + base + off, xs)
            tl.store(op, (o.to(tl.bfloat16).to(tl.float32) + dl).to(tl.bfloat16))
            tl.debug_barrier()
            sm = jj >= 1
            qs = (slot * M + jj - 1) * H + h
            tl.store(QP + qs[:, None] * K + kk[None, :], Rc.to(tl.uint8, bitcast=True), mask=sm[:, None] & (kk[None, :] < K))
            tl.store(QPS + qs, Rs, mask=sm)
            tl.store(QV + qs[:, None] * V + vv[None, :], Vc, mask=sm[:, None] & (vv[None, :] < V))
            tl.store(QVS + qs, Vs, mask=sm)
            ql = (slot * M + M - 1) * H + h
            tl.store(QP + ql * K + kk, pc.to(tl.uint8, bitcast=True)); tl.store(QPS + ql, ps)
            tl.store(QV + ql * V + vv, vc.to(tl.uint8, bitcast=True)); tl.store(QVS + ql, vs)
        tl.debug_barrier()
        Qp += sq_t; Kp += sk_t; Vp += sv_t; Gp += sg_t; Bp += sb_t; Op += so_t


def loop_decode(ssm, idx, j, q, k, v, g, beta):
    """q, k [TT, N, HK, K], v [TT, N, H, V] (contiguous), g, beta [TT, N, H] fp32 -> o [TT, N, H, V] (v dtype); ssm [NS, H, V, K] fp32 updated in place (state after token TT)."""
    L = _layer(j, ssm.device); TT, N, HK, K = q.shape; NS, H, V, K2 = ssm.shape
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous() and g.is_contiguous() and beta.is_contiguous() and K == K2
    o = torch.empty(TT, N, H, V, dtype=v.dtype, device=v.device); QP, QPS, QV, QVS = _queue(j, ssm)
    _fdecT[(N * H,)](ssm, ssm.stride(0), ssm.stride(1), TT, N * HK * K, N * HK * K, N * H * V, N * H, N * H, N * H * V, idx, L['BW'], L['WT'], q, k, v, K * HK, K, K * HK, K, V * H, V, g, beta, o,
                     QP, QPS, QV, QVS, K ** -0.5, H=H, REP=H // HK, K=K, V=V, M=M_PW, FAST=S['fast'], DBG=int(__import__('os').environ.get('E128_DBG', '0')), num_warps=S['nw'], enable_fp_fusion=False)
    return o
