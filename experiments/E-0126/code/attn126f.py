"""E-0126 p7 step 2: _attn_split_f = engine98t._attn_split_t with the two dots in fp16 / bf16 (fp32 accumulate) instead of tf32.
The dequantised K / V are bf16-rounded values (exactly representable in fp16 unless |x| < 6e-5 [subnormal] ; bf16 exact always); q (fp32, rotated) and p (fp32 in [0,1]) are rounded
to the dot dtype: fp16 keeps 11 mantissa bits (tf32: 10), bf16 8. Half-size K / V tiles halve shared memory so BT 128 / 256 fit (longer contiguous word loads per d row).
  python attn126f.py bench [done=12000] [w=2]       microbench vs _attn_split_t baseline: ms / layer call, max|diff|, rel diff of the attention output
  E126_ATT=f16|bf16 (env, read at import by arms126.add()): engine uses _attn_split_f at E126_BT (default 64) / E126_NWA."""
import os, sys
import triton, triton.language as tl
import engine98t as ET, engine98j as EJ, engine98f as EF
import torch

DT = os.environ.get('E126_ATT', '')


@triton.jit
def _attn_split_f(Qp, AK32, AKbf, AV32, AVbf, META, DONE, MO, LO, OO, rowk, rowv, scale, i2, i3, i4, i8, NST,
                  NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, SPL: tl.constexpr, GQ: tl.constexpr,
                  PREC: tl.constexpr, VEC: tl.constexpr, DOT: tl.constexpr, U2: tl.constexpr):
    pid = tl.program_id(0); sp = tl.program_id(1)
    r = pid // NKV; h = pid % NKV
    done = tl.load(DONE + r).to(tl.int32)
    if sp * SPL < done:
        wk = tl.load(META + r * 3); wv = tl.load(META + r * 3 + 1); T = tl.load(META + r * 3 + 2)
        t_end = tl.minimum(done, sp * SPL + SPL)
        rr = tl.arange(0, RP); d = tl.arange(0, D)
        q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0).to(DOT)
        m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
        r64 = r.to(tl.int64)
        rk32 = r64 * rowk; rkbf = r64 * rowk * 2; rv32 = r64 * rowv; rvbf = r64 * rowv * 2
        for t0 in range(sp * SPL, t_end, BT):
            t = t0 + tl.arange(0, BT)
            if U2:
                k = _ktv2(AK32, AKbf, rk32, rkbf, h, T, wk, t0, t, d, NKV, D, GQ, BT, i2, i3, i4, i8).to(DOT)
            else:
                k = ET._ktv(AK32, AKbf, rk32, rkbf, h, T, wk, t0, t, d, NKV, D, GQ, BT, i2, i3, i4, i8).to(DOT)
            s = tl.dot(q, k, input_precision=PREC) * scale
            mnew = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
            if U2:
                v = _vtv2(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, GQ, BT, i2, i3, i4, i8).to(DOT)
            else:
                v = ET._vtv(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, GQ, BT, i2, i3, i4, i8).to(DOT)
            l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p.to(DOT), v, input_precision=PREC); m = mnew
        o = (pid.to(tl.int64) * NST + sp) * RP + rr
        tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)


# ---- p7 a1: unpack without tl.reshape (per-element gathers of the word / scale; same arithmetic -> bitwise equal values)
@triton.jit
def _kunp2(AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, W: tl.constexpr, inv):
    PER: tl.constexpr = 32 // W
    n1 = NKV * D * T * W // 8
    n2 = NKV * D * (T // GQ) * 2
    TW = T * W // 32
    tt = t0 + tl.arange(0, BT)
    wd = tl.load(AK32 + rb32 + h * D * TW + d[:, None] * TW + (tt // PER)[None, :])
    c = (wd >> ((tt % PER) * W)[None, :]) & ((1 << W) - 1)
    sidx = rbbf + n1 // 2 + h * D * (T // GQ) + d * (T // GQ) + t0 // GQ
    mx = tl.load(AKbf + sidx).to(tl.float32); mn = tl.load(AKbf + sidx + n2 // 2).to(tl.float32)
    s = tl.maximum((mx - mn) * inv, 1e-10)
    return (c.to(tl.float32) * s[:, None] + mn[:, None]).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _vunp2(AV32, AVbf, rb32, rbbf, h, T, t, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, W: tl.constexpr, inv):
    PER: tl.constexpr = 32 // W; DW: tl.constexpr = D * W // 32; NG: tl.constexpr = D // GQ
    n1 = NKV * D * T * W // 8
    n2 = NKV * D * (T // GQ) * 2
    dd = tl.arange(0, D)
    wd = tl.load(AV32 + rb32 + h * T * DW + t[:, None] * DW + (dd // PER)[None, :])
    c = (wd >> ((dd % PER) * W)[None, :]) & ((1 << W) - 1)
    sidx = rbbf + n1 // 2 + h * T * NG + t[:, None] * NG + (dd // GQ)[None, :]
    mx = tl.load(AVbf + sidx).to(tl.float32); mn = tl.load(AVbf + sidx + n2 // 2).to(tl.float32)
    s = tl.maximum((mx - mn) * inv, 1e-10)
    return (c.to(tl.float32) * s + mn).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ktv2(AK32, AKbf, rb32, rbbf, h, T, w, t0, t, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, i2, i3, i4, i8):
    if w == 2:
        k = _kunp2(AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV, D, GQ, BT, 2, i2)
    elif w == 4:
        k = _kunp2(AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV, D, GQ, BT, 4, i4)
    elif w == 8:
        k = _kunp2(AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV, D, GQ, BT, 8, i8)
    else:
        k = ET._ktt(AK32, AKbf, rb32, rbbf, h, T, w, t0, t, d, NKV, D, GQ, i2, i3, i4, i8)
    return k


@triton.jit
def _vtv2(AV32, AVbf, rb32, rbbf, h, T, w, t, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, i2, i3, i4, i8):
    if w == 2:
        v = _vunp2(AV32, AVbf, rb32, rbbf, h, T, t, NKV, D, GQ, BT, 2, i2)
    elif w == 4:
        v = _vunp2(AV32, AVbf, rb32, rbbf, h, T, t, NKV, D, GQ, BT, 4, i4)
    elif w == 8:
        v = _vunp2(AV32, AVbf, rb32, rbbf, h, T, t, NKV, D, GQ, BT, 8, i8)
    else:
        v = EJ._vtg(AV32, AVbf, rb32, rbbf, h, T, w, t, d, NKV, D, GQ, i2, i3, i4, i8)
    return v


class Launch:
    """drop-in for ET._attn_split_t[grid](...): same call, dot dtype DOT."""
    def __init__(s, dot, u2=False): s.dot = dot; s.u2 = u2

    def __getitem__(s, grid):
        def call(*a, **kw):
            kw.pop('enable_fp_fusion', None)
            return _attn_split_f[grid](*a, DOT=s.dot, U2=s.u2, enable_fp_fusion=False, **kw)
        return call


def install(dt, bt=None, nw=None):
    u2 = dt.endswith('u'); dt = dt.rstrip('u')       # 'f32u' = tf32 dots + gather unpack (bitwise vs baseline), 'f16u' = fp16 dots + gather unpack
    ET._attn_split_t = Launch({'f32': tl.float32, 'f16': tl.float16, 'bf16': tl.bfloat16}[dt], u2)
    if bt: ET.BT = bt
    if nw: ET.NW = nw


if DT and __name__ != '__main__':
    install(DT, int(os.environ.get('E126_BT', '64')), int(os.environ.get('E126_NWA', '8')))
