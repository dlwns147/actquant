"""E-0126 p7 step 2: _attn_split_q = engine98t._attn_split_t with the dequantisation folded out of the element loops.
  K (scales mx / mn per [d, 128-token group]):  q . (c * s_d + mn_d) = (q * s_d) . c + q . mn_d   -> scale q once per tile, dot with the integer codes (exact in fp16), + bias.
  V (scales per [token, 128-d group g]):         sum_t p_t (c_td s_tg + mn_tg) = (p * s_g) . c_g + sum_t p_t mn_tg  -> one dot per d-group, accumulators acc0 / acc1 (D = 256, GQ = 128).
  No per-element fma, no bf16 round trip of the dequantised value: the stored codec value is still (code * scale + mn); the old kernel additionally rounded it to bf16 (rel 4e-3 per element),
  so the new scores are slightly CLOSER to the exact dequantised values (numerics change, D-081: small). q * s_d and p * s are rounded to fp16 (11 bits; tf32 = 10).
  widths 2 / 4 / 8 take this path; other widths (3, 6, 16 ...) the old dequantise + tf32 dot.
  E126_ATT=q (env, arms126.add()) installs it for the standard engine (E126_BT, E126_NWA); attn126g.py kind 'q' / 'qb' (fp16 / bf16 dot)."""
import os
import triton, triton.language as tl
import engine98t as ET, engine98j as EJ, engine98f as EF


@triton.jit
def _kscore(qf, AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, W: tl.constexpr, inv, DOT: tl.constexpr):
    PER: tl.constexpr = 32 // W; NWD: tl.constexpr = BT // PER
    n1 = NKV * D * T * W // 8
    n2 = NKV * D * (T // GQ) * 2
    TW = T * W // 32
    j = tl.arange(0, NWD); sh = tl.arange(0, PER) * W
    wd = tl.load(AK32 + rb32 + h * D * TW + d[:, None] * TW + (t0 // PER + j)[None, :])
    c = tl.reshape((wd[:, :, None] >> sh[None, None, :]) & ((1 << W) - 1), [D, BT])
    sidx = rbbf + n1 // 2 + h * D * (T // GQ) + d * (T // GQ) + t0 // GQ
    mx = tl.load(AKbf + sidx).to(tl.float32); mn = tl.load(AKbf + sidx + n2 // 2).to(tl.float32)
    s = tl.maximum((mx - mn) * inv, 1e-10)
    qs = (qf * s[None, :]).to(DOT)
    bq = tl.sum(qf * mn[None, :], 1)
    return tl.dot(qs, c.to(DOT)) + bq[:, None]


@triton.jit
def _vgrp(p, acc, alpha, AV32, AVbf, rb32, rbbf, h, T, t, g: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, W: tl.constexpr, inv, DOT: tl.constexpr):
    PER: tl.constexpr = 32 // W; DW: tl.constexpr = D * W // 32; NG: tl.constexpr = D // GQ; GW: tl.constexpr = GQ * W // 32
    n1 = NKV * D * T * W // 8
    n2 = NKV * D * (T // GQ) * 2
    jw = tl.arange(0, GW); sh = tl.arange(0, PER) * W
    wd = tl.load(AV32 + rb32 + h * T * DW + t[:, None] * DW + (g * GW + jw)[None, :])
    c = tl.reshape((wd[:, :, None] >> sh[None, None, :]) & ((1 << W) - 1), [BT, GQ])
    sidx = rbbf + n1 // 2 + h * T * NG + t * NG + g
    mx = tl.load(AVbf + sidx).to(tl.float32); mn = tl.load(AVbf + sidx + n2 // 2).to(tl.float32)
    s = tl.maximum((mx - mn) * inv, 1e-10)
    return acc * alpha[:, None] + tl.dot((p * s[None, :]).to(DOT), c.to(DOT)) + tl.sum(p * mn[None, :], 1)[:, None]


@triton.jit
def _attn_split_q(Qp, AK32, AKbf, AV32, AVbf, META, DONE, MO, LO, OO, rowk, rowv, scale, i2, i3, i4, i8, NST,
                  NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, SPL: tl.constexpr, GQ: tl.constexpr,
                  PREC: tl.constexpr, VEC: tl.constexpr, DOT: tl.constexpr):
    pid = tl.program_id(0); sp = tl.program_id(1)
    r = pid // NKV; h = pid % NKV
    done = tl.load(DONE + r).to(tl.int32)
    if sp * SPL < done:
        wk = tl.load(META + r * 3); wv = tl.load(META + r * 3 + 1); T = tl.load(META + r * 3 + 2)
        t_end = tl.minimum(done, sp * SPL + SPL)
        rr = tl.arange(0, RP); d = tl.arange(0, D)
        qf = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
        m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32)
        acc0 = tl.zeros([RP, GQ], tl.float32); acc1 = tl.zeros([RP, GQ], tl.float32); accf = tl.zeros([RP, D], tl.float32)
        r64 = r.to(tl.int64)
        rk32 = r64 * rowk; rkbf = r64 * rowk * 2; rv32 = r64 * rowv; rvbf = r64 * rowv * 2
        fastv = (wv == 2) | (wv == 4) | (wv == 8)
        for t0 in range(sp * SPL, t_end, BT):
            t = t0 + tl.arange(0, BT)
            if wk == 2:
                s = _kscore(qf, AK32, AKbf, rk32, rkbf, h, T, t0, d, NKV, D, GQ, BT, 2, i2, DOT)
            elif wk == 4:
                s = _kscore(qf, AK32, AKbf, rk32, rkbf, h, T, t0, d, NKV, D, GQ, BT, 4, i4, DOT)
            elif wk == 8:
                s = _kscore(qf, AK32, AKbf, rk32, rkbf, h, T, t0, d, NKV, D, GQ, BT, 8, i8, DOT)
            else:
                k = ET._ktt(AK32, AKbf, rk32, rkbf, h, T, wk, t0, t, d, NKV, D, GQ, i2, i3, i4, i8)
                s = tl.dot(qf, k, input_precision='tf32')
            s = s * scale
            mnew = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
            if wv == 2:
                acc0 = _vgrp(p, acc0, alpha, AV32, AVbf, rv32, rvbf, h, T, t, 0, NKV, D, GQ, BT, 2, i2, DOT)
                acc1 = _vgrp(p, acc1, alpha, AV32, AVbf, rv32, rvbf, h, T, t, 1, NKV, D, GQ, BT, 2, i2, DOT)
            elif wv == 4:
                acc0 = _vgrp(p, acc0, alpha, AV32, AVbf, rv32, rvbf, h, T, t, 0, NKV, D, GQ, BT, 4, i4, DOT)
                acc1 = _vgrp(p, acc1, alpha, AV32, AVbf, rv32, rvbf, h, T, t, 1, NKV, D, GQ, BT, 4, i4, DOT)
            elif wv == 8:
                acc0 = _vgrp(p, acc0, alpha, AV32, AVbf, rv32, rvbf, h, T, t, 0, NKV, D, GQ, BT, 8, i8, DOT)
                acc1 = _vgrp(p, acc1, alpha, AV32, AVbf, rv32, rvbf, h, T, t, 1, NKV, D, GQ, BT, 8, i8, DOT)
            else:
                v = EJ._vtg(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, GQ, i2, i3, i4, i8)
                accf = accf * alpha[:, None] + tl.dot(p, v, input_precision='tf32')
            l = l * alpha + tl.sum(p, 1); m = mnew
        o = (pid.to(tl.int64) * NST + sp) * RP + rr
        tl.store(MO + o, m); tl.store(LO + o, l)
        dg = tl.arange(0, GQ)
        if fastv:
            tl.store(OO + o[:, None] * D + dg[None, :], acc0); tl.store(OO + o[:, None] * D + GQ + dg[None, :], acc1)
        else:
            tl.store(OO + o[:, None] * D + d[None, :], accf)


class Launch:
    def __init__(s, dot): s.dot = dot

    def __getitem__(s, grid):
        def call(*a, **kw):
            kw.pop('enable_fp_fusion', None)
            return _attn_split_q[grid](*a, DOT=s.dot, enable_fp_fusion=False, **kw)
        return call


def install(kind='q', bt=None, nw=None):
    assert EJ.KVG == 128, 'attn126q: D = 256 / GQ = 128 only'
    ET._attn_split_t = Launch(tl.float16 if kind == 'q' else tl.bfloat16)
    if bt: ET.BT = bt
    if nw: ET.NW = nw
