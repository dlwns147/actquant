"""engine93.py's Triton decode kernels (verbatim section @triton.jit .. attn_decode), in a real file: Triton refuses @jit from exec (E-0093 call 5)."""
import torch
import triton
import triton.language as tl
CH, BN = 512, 32


@triton.jit
def _attn_bf16(Q, LENS, K, V, PM, PL, PA, NKV, TMAX, NCH, scale, CH: tl.constexpr, BN: tl.constexpr, G: tl.constexpr,
               D: tl.constexpr):
    bh = tl.program_id(0); c = tl.program_id(1); b = bh // NKV
    L = tl.load(LENS + b) + 1; t_lo = c * CH
    if t_lo < L:
        og = tl.arange(0, 16); od = tl.arange(0, D)
        q = tl.load(Q + (bh * G + og[:, None]) * D + od[None, :], mask=og[:, None] < G, other=0.).to(tl.float32)
        m = tl.full([16], float('-inf'), tl.float32); l = tl.zeros([16], tl.float32); acc = tl.zeros([16, D], tl.float32)
        t_hi = tl.minimum(t_lo + CH, L)
        for t0 in range(t_lo, t_hi, BN):
            ot = t0 + tl.arange(0, BN); mt = ot < t_hi
            off = (bh.to(tl.int64) * TMAX + ot[:, None]) * D + od[None, :]
            k = tl.load(K + off, mask=mt[:, None], other=0.).to(tl.float32)
            v = tl.load(V + off, mask=mt[:, None], other=0.).to(tl.float32)
            s = tl.dot(q, tl.trans(k), input_precision='ieee') * scale
            s = tl.where(mt[None, :], s, float('-inf'))
            mn = tl.maximum(m, tl.max(s, 1)); al = tl.exp(m - mn); p = tl.exp(s - mn[:, None])
            l = l * al + tl.sum(p, 1); acc = acc * al[:, None] + tl.dot(p, v, input_precision='ieee'); m = mn
        o = (bh * NCH + c) * 16 + og
        tl.store(PM + o, m); tl.store(PL + o, l); tl.store(PA + o[:, None] * D + od[None, :], acc)


@triton.jit
def _deq(code, s, mn):
    return ((code.to(tl.float32) * s.to(tl.float32)).to(tl.bfloat16).to(tl.float32) + mn.to(tl.float32)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _attn_packed(Q, QR, LENS, KQ, KS, KM, VQ, VS, VM, KSK, KRG, VSK, VRG, PM, PL, PA, PAQ, NKV, TMAX, NCH, FK, scale,
                 KB: tl.constexpr, KG: tl.constexpr, VB: tl.constexpr, VG: tl.constexpr, CH: tl.constexpr, BN: tl.constexpr,
                 G: tl.constexpr, D: tl.constexpr, RK: tl.constexpr, RV: tl.constexpr, SV: tl.constexpr, RES: tl.constexpr):
    bh = tl.program_id(0); c = tl.program_id(1); b = bh // NKV
    ln = tl.load(LENS + b); L = ln + 1; t_lo = c * CH
    if t_lo < L:
        KPF: tl.constexpr = 32 // KB; VPF: tl.constexpr = 32 // VB
        kq_end = (ln // RES) * RES; vq_end = ln - RES
        og = tl.arange(0, 16); od = tl.arange(0, D)
        qo = (bh * G + og[:, None]) * D + od[None, :]
        q = tl.load(Q + qo, mask=og[:, None] < G, other=0.).to(tl.float32)
        qr = tl.load(QR + qo, mask=og[:, None] < G, other=0.).to(tl.float32)
        m = tl.full([16], float('-inf'), tl.float32); l = tl.zeros([16], tl.float32)
        acc = tl.zeros([16, D], tl.float32); accq = tl.zeros([16, D], tl.float32)
        t_hi = tl.minimum(t_lo + CH, L); bh64 = bh.to(tl.int64)
        for t0 in range(t_lo, t_hi, BN):
            ot = t0 + tl.arange(0, BN); mt = ot < t_hi
            # ---- K: sink (t < FK) | packed [FK, kq_end) | ring (>= kq_end)
            u_ks = mt & (ot < FK); u_kq = mt & (ot >= FK) & (ot < kq_end); u_kr = mt & (ot >= FK) & (ot >= kq_end)
            kfp = tl.load(KSK + (bh64 * RK + ot[:, None]) * D + od[None, :], mask=u_ks[:, None], other=0.).to(tl.float32)
            kfp = tl.where(u_kr[:, None], tl.load(KRG + (bh64 * RK + (ot[:, None] % RK)) * D + od[None, :], mask=u_kr[:, None], other=0.).to(tl.float32), kfp)
            w = tl.load(KQ + (bh64 * D + od[None, :]) * (TMAX // KPF) + ot[:, None] // KPF, mask=u_kq[:, None], other=0)
            code = (w >> ((ot[:, None] % KPF) * KB)) & ((1 << KB) - 1)
            so = (bh64 * D + od[None, :]) * (TMAX // KG) + ot[:, None] // KG
            kq = _deq(code, tl.load(KS + so, mask=u_kq[:, None], other=0.), tl.load(KM + so, mask=u_kq[:, None], other=0.))
            s_fp = tl.dot(q, tl.trans(kfp), input_precision='ieee') * scale
            s_q = tl.dot(qr, tl.trans(kq), input_precision='ieee') * scale
            s = tl.where(u_kq[None, :], s_q, s_fp)
            s = tl.where(mt[None, :], s, float('-inf'))
            # ---- V: sink (t < SV) | packed [SV, vq_end) | ring
            u_vs = mt & (ot < SV); u_vq = mt & (ot >= SV) & (ot < vq_end); u_vr = mt & (ot >= SV) & (ot >= vq_end)
            vfp = tl.load(VSK + (bh64 * 16 + ot[:, None]) * D + od[None, :], mask=u_vs[:, None], other=0.).to(tl.float32)
            vfp = tl.where(u_vr[:, None], tl.load(VRG + (bh64 * RV + (ot[:, None] % RV)) * D + od[None, :], mask=u_vr[:, None], other=0.).to(tl.float32), vfp)
            row = bh64 * TMAX + ot[:, None]
            w = tl.load(VQ + row * (D // VPF) + od[None, :] // VPF, mask=u_vq[:, None], other=0)
            code = (w >> ((od[None, :] % VPF) * VB)) & ((1 << VB) - 1)
            so = row * (D // VG) + od[None, :] // VG
            vq = _deq(code, tl.load(VS + so, mask=u_vq[:, None], other=0.), tl.load(VM + so, mask=u_vq[:, None], other=0.))
            mn = tl.maximum(m, tl.max(s, 1)); al = tl.exp(m - mn); p = tl.exp(s - mn[:, None])
            l = l * al + tl.sum(p, 1)
            acc = acc * al[:, None] + tl.dot(tl.where(u_vq[None, :], 0., p), vfp, input_precision='ieee')
            accq = accq * al[:, None] + tl.dot(tl.where(u_vq[None, :], p, 0.), vq, input_precision='ieee')
            m = mn
        o = (bh * NCH + c) * 16 + og
        tl.store(PM + o, m); tl.store(PL + o, l)
        tl.store(PA + o[:, None] * D + od[None, :], acc); tl.store(PAQ + o[:, None] * D + od[None, :], accq)


@triton.jit
def _combine(LENS, PM, PL, PA, OUT, NKV, NCH, CH: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    bh = tl.program_id(0); b = bh // NKV
    n = (tl.load(LENS + b) + 1 + CH - 1) // CH
    og = tl.arange(0, 16); od = tl.arange(0, D)
    M = tl.full([16], float('-inf'), tl.float32)
    for c in range(0, n):
        M = tl.maximum(M, tl.load(PM + (bh * NCH + c) * 16 + og))
    den = tl.zeros([16], tl.float32); acc = tl.zeros([16, D], tl.float32)
    for c in range(0, n):
        o = (bh * NCH + c) * 16 + og; w = tl.exp(tl.load(PM + o) - M)
        den = den + w * tl.load(PL + o); acc = acc + w[:, None] * tl.load(PA + o[:, None] * D + od[None, :])
    res = acc / den[:, None]
    tl.store(OUT + (bh * G + og[:, None]) * D + od[None, :], res, mask=og[:, None] < G)


def attn_decode(q, lens, K, V, nch, nkv=8, G=4):
    """q (A, nkv*G, D) bf16; lens (A,) int32 = current position of each row; K / V (>=A, nkv, TMAX, D) bf16 -> fp32 (A, nkv*G, D)."""
    A, _, D = q.shape; TMAX = K.shape[2]
    PM = torch.empty(A * nkv, nch, 16, device=q.device); PL = torch.empty_like(PM); PA = torch.empty(A * nkv, nch, 16, D, device=q.device)
    _attn_bf16[(A * nkv, nch)](q.contiguous(), lens, K, V, PM, PL, PA, nkv, TMAX, nch, D ** -0.5, CH=CH, BN=BN, G=G, D=D, num_warps=4, num_stages=1)
    out = torch.empty(A, nkv * G, D, device=q.device)
    _combine[(A * nkv,)](lens, PM, PL, PA, out, nkv, nch, CH=CH, G=G, D=D, num_warps=4)
    return out


