"""E-0098 exec_12: W4 decode GEMM variants that must give the SAME bits as engine98f._w4mm (engine98g's default 'tri' path).
 - deqT(lin): the dequantized weight [N, K] bf16 (lin.dense()'s layout; unit12 checks dense() == the kernel formula bitwise), computed ONCE by a Triton kernel with _w4mm's exact in-register formula
   (bf16(div_rn((c - z) * sc, sv)), no FMA). Cached on the module (lin._wqT).
 - w4c(x, lin, M): _w4mm's tiling (BN 64, BK 128, split S from w4cfg, num_warps 8, num_stages 2, fixed-order sum of the S partials),
   but the bf16 weight tile is LOADED from the cache instead of recomputed: the operands of every tl.dot are the same bits.
 - M (rows per call) is a constexpr; any M in (16, 32, 64, 128, 256) uses the same per-row K order (row-count tiering test).
"""
import torch
import triton
import triton.language as tl
import engine98f as EF


@triton.jit
def _deqT(CT, SCT, ZT, SV, WQ, N, K, BN: tl.constexpr, BK: tl.constexpr):
    pn = tl.program_id(0); pk = tl.program_id(1)
    rn = pn * BN + tl.arange(0, BN); kk = pk * BK + tl.arange(0, BK)
    wd = tl.load(CT + (kk // 8)[:, None].to(tl.int64) * N + rn[None, :])
    c = (wd >> ((kk % 8) * 4)[:, None]) & 15
    g = (pk * BK) // 128
    sc = tl.load(SCT + g * N + rn); z = tl.load(ZT + g * N + rn).to(tl.float32); sv = tl.load(SV + kk)
    q = (c.to(tl.float32) - z[None, :]) * sc[None, :]
    wq = tl.div_rn(q, sv[:, None]).to(tl.bfloat16)
    tl.store(WQ + rn[None, :].to(tl.int64) * K + kk[:, None], wq)          # [N, K] layout (= lin.dense()'s)


@triton.jit
def _w4c(X, WQ, PO, N, K, KS, M: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pn = tl.program_id(0); ps = tl.program_id(1)
    rm = tl.arange(0, M); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((M, BN), dtype=tl.float32)
    for kb in range(0, KS, BK):
        kk = ps * KS + kb + rk
        x = tl.load(X + rm[:, None] * K + kk[None, :])
        wq = tl.load(WQ + rn[None, :].to(tl.int64) * K + kk[:, None])     # [BK, BN] tile of the [N, K] cache
        acc = tl.dot(x, wq, acc)
    tl.store(PO + (ps * M + rm[:, None]).to(tl.int64) * N + rn[None, :], acc)


SRC = dict(mode='dense')          # 'dense' = cache lin.dense() (torch deq, the prefill weight); 'tri' = _deqT (the decode kernel's formula)


def deq_tri(lin):
    N, K = lin.out_features, lin.in_features
    ct, sct, zt = EF._tr(lin)
    wq = torch.empty(N, K, device=ct.device, dtype=torch.bfloat16)
    _deqT[(N // 64, K // 128)](ct, sct, zt, lin.sv, wq, N, K, BN=64, BK=128, num_warps=4, enable_fp_fusion=False)
    return wq


def deqT(lin):
    """the cached bf16 weight [N, K] (made once)."""
    if getattr(lin, '_wd', None) is None:
        lin._wd = lin.dense().contiguous() if SRC['mode'] == 'dense' else deq_tri(lin)
    return lin._wd


def w4c(x, lin):
    """x bf16 [M, K] -> bf16 [M, N]; bits equal to EF.w4mm(x, lin) when M == EF.MF (tested by unit12)."""
    M, K = x.shape; N = lin.out_features; BN, BK, S = EF.w4cfg(N, K)
    assert N % BN == 0 and K % (S * BK) == 0 and M in (16, 32, 64, 128, 256)
    wq = deqT(lin)
    Pp = torch.empty(S, M, N, device=x.device, dtype=torch.float32)
    _w4c[(N // BN, S)](x.contiguous(), wq, Pp, N, K, K // S, M=M, BN=BN, BK=BK, num_warps=8, num_stages=2, enable_fp_fusion=False)
    o = Pp[0]
    for s in range(1, S): o = o + Pp[s]
    return o.to(torch.bfloat16)


def w4m(x, lin):
    """engine98f's kernel at any M (no MF assert): for the row-count invariance test of the CURRENT kernel."""
    M, K = x.shape; N = lin.out_features; BN, BK, S = EF.w4cfg(N, K)
    ct, sct, zt = EF._tr(lin)
    Pp = torch.empty(S, M, N, device=x.device, dtype=torch.float32)
    EF._w4mm[(N // BN, S)](x.contiguous(), ct, sct, zt, lin.sv, Pp, N, K, K // S, M=M, BN=BN, BK=BK, num_warps=8, num_stages=2, enable_fp_fusion=False)
    o = Pp[0]
    for s in range(1, S): o = o + Pp[s]
    return o.to(torch.bfloat16)
