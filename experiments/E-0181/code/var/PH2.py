"""E-0126 p2 gdn126s: speed variants of gdn126._stx (one launch per bit class, one program per (row, head)). Every switch is a constexpr;
all OFF = gdn126._stx (same expressions). Switches:
  RC  (bytes-equal by construction): 4/6/8-bit heads do not write O' to the fp32 scratch X (64 KiB write + read per head-row); pass 2
      decodes the old codes again and recomputes O' with the same expressions (t, om, v0), so O' is the same value; the row-factor store
      (aux[0:K], read by the decode of later blocks) is moved after the last block.
  DX  (exact where Markstein holds): every per-element IEEE division x / d of the encoder (x / r, y0 / c0, y0 / c) becomes
      q0 = x * y, y = RN(1 / d) once per row / column, then q = fma(fma(-q0, d, x), y, q0)  (correctly rounded when y = RN(1 / d) and no
      under/overflow; measured, not assumed).
  FD  (changes codes): x * RN(1 / d) without the correction (gdn126 FD).
  WP  (bytes-equal): pack: codes go to memory as int32 words (8-bit: 4 codes, 4-bit: 8, 2-bit: 16, 6-bit: 16 codes in 3 words) instead of
      byte stores; unpack: decode loads int32 words and splits them in registers (6-bit: 3 words -> 16 codes) instead of one / two byte
      gathers per element. Needs codes rows 4-byte aligned (head code sizes are multiples of 4096 B; checked in step()).
  FQ  (changes o only): gdn126 FQ.
  per-class num_warps: step(nw={class: NW}).
"""
import os, json
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from gdn98k import _fp8, _half
from gdn98x import _codes_c


@triton.jit
def _div(x, d, y, DX: tl.constexpr, FD: tl.constexpr):
    """x / d with y = RN(1 / d) (broadcast shapes as the caller): DX = Markstein-corrected product, FD = plain product, else IEEE div."""
    if DX:
        q0 = x * y
        q = tl.fma(tl.fma(-q0, d, x), y, q0)
        return tl.where(d == 0, q0, q)      # E-0171: d == 0 -> y = inf and x * inf is the IEEE quotient (+-inf / NaN); the correction term would give NaN
    elif FD:
        return x * y
    else:
        return tl.div_rn(x, d)



@triton.jit
def _hash32(x):
    """lowbias32 on uint32 (E-0170 dithlib170.H)"""
    x = x.to(tl.uint32)
    x = x ^ (x >> 16); x = x * 2146121005
    x = x ^ (x >> 15); x = x * 2221713035
    x = x ^ (x >> 16)
    return x


@triton.jit
def _dith(DM: tl.constexpr, t, seedv, key, psi=None):
    """dither d in [-1/2, 1/2) for encode count t (uint32 scalar), key uint32 [K, CB] (E-0170 dithlib170): DM 1 = quad, 2 = iid"""
    if DM == 1:
        if psi is None:
            psi = _hash32(_hash32(key) ^ 2769747969)
        P = (t * t) * 2654435769 + t * psi
    else:
        s = _hash32(seedv ^ _hash32(t + 19088743))
        P = _hash32(key ^ s)
    return (P >> 8).to(tl.float32) * 5.9604644775390625e-08 - 0.5


@triton.jit
def _unpack(CODES, C32, cbase, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr):
    """codes of block cb as fp32 [K, CB] (unsigned offsets 0 .. 2^BC - 1)."""
    RB: tl.constexpr = (V * BC) // 8
    if WP:
        RW: tl.constexpr = RB // 4
        wb = cbase // 4
        if BC == 6 or BC == 3:
            NPH: tl.constexpr = 48 // BC
            G: tl.constexpr = CB // (2 * NPH)
            g = cb * G + tl.arange(0, G)
            p = C32 + wb + kk[:, None] * RW + g[None, :] * 3
            w0 = tl.load(p).to(tl.int64) & 4294967295; w1 = tl.load(p + 1).to(tl.int64) & 4294967295; w2 = tl.load(p + 2).to(tl.int64) & 4294967295
            h0 = w0 | ((w1 & 65535) << 32)
            h1 = (w1 >> 16) | (w2 << 16)
            hh = tl.join(h0, h1)                                   # [K, G, 2]
            sh = (tl.arange(0, NPH) * BC).to(tl.int64)
            code = tl.reshape((hh[:, :, :, None] >> sh[None, None, None, :]) & ((1 << BC) - 1), [K, CB]).to(tl.int32)
        else:
            PER: tl.constexpr = 32 // BC
            G: tl.constexpr = CB // PER
            g = cb * G + tl.arange(0, G)
            w = tl.load(C32 + wb + kk[:, None] * RW + g[None, :])
            sh = tl.arange(0, PER) * BC
            code = tl.reshape((w[:, :, None] >> sh[None, None, :]) & ((1 << BC) - 1), [K, CB])
    else:
        if BC == 8:
            code = tl.load(CODES + cbase + kk[:, None] * RB + cc_[None, :]).to(tl.int32)
        elif BC == 4:
            byt = tl.load(CODES + cbase + kk[:, None] * RB + (cc_ >> 1)[None, :]).to(tl.int32)
            code = (byt >> ((cc_ & 1) * 4)[None, :]) & 15
        elif BC == 2:
            byt = tl.load(CODES + cbase + kk[:, None] * RB + (cc_ >> 2)[None, :]).to(tl.int32)
            code = (byt >> ((cc_ & 3) * 2)[None, :]) & 3
        else:
            bit = cc_ * BC
            bi = (bit >> 3)[None, :]
            lo = tl.load(CODES + cbase + kk[:, None] * RB + bi).to(tl.int32)
            hi = tl.load(CODES + cbase + kk[:, None] * RB + bi + 1, mask=(kk[:, None] < K) & (bi + 1 < RB), other=0).to(tl.int32)
            code = ((lo | (hi << 8)) >> (bit & 7)[None, :]) & ((1 << BC) - 1)
    return code.to(tl.float32)


@triton.jit
def _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr, DM: tl.constexpr = 0, tp=0, seedv=0, kbase=0):
    """gdn98x._dec_c (BC != 0, DEC = 1) with the unpack above (same values)."""
    if BC == 16:
        x = tl.load(AUX + abase + kk[:, None] * V + cc_[None, :]).to(tl.float32)
    else:
        code = _unpack(CODES, C32, cbase, kk, cc_, cb, K, V, CB, BC, WP)
        if BC == 2:
            z = code * 2 - 3
            rr = tl.load(AUX + abase + kk[:, None] * (V // 32) + (cc_ // 32)[None, :]).to(tl.float32)
            ccv = tl.load(AUX + abase + K * V // 32 + cc_).to(tl.float32)
            if DM:      # E-0170: subtractive dither of the previous encode (count tp): x = s clamp(z - 2 d, -3, 3)
                key = ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32)
                dd = _dith(DM, tp, seedv, key)
                x = (rr * ccv[None, :]) * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0)
            else:
                x = (rr * ccv[None, :]) * z
        else:
            z = code - ((1 << (BC - 1)) - 1)
            rf = tl.load(AUX + abase + kk).to(tl.float32)
            ccv = tl.load(AUX + abase + K + cc_).to(tl.float32)
            x = (rf[:, None] * ccv[None, :]) * z
    return x


@triton.jit
def _dec_q(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, WP: tl.constexpr, tp, kbase, PT=None, PS=1):
    """E-0171: _dec for BC == 2, DM == 1 that also returns psi (position only, so the encode of the same block reuses it); psi from the table PT when given"""
    code = _unpack(CODES, C32, cbase, kk, cc_, cb, K, V, CB, 2, WP)
    z = code * 2 - 3
    rr = tl.load(AUX + abase + kk[:, None] * (V // 32) + (cc_ // 32)[None, :]).to(tl.float32)
    ccv = tl.load(AUX + abase + K * V // 32 + cc_).to(tl.float32)
    key = ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32)
    if PT is None:
        psi = _hash32(_hash32(key) ^ 2769747969)
    else:
        tidx = ((kbase + cc_[None, :]) * 128 + kk[:, None] * PS).to(tl.uint32)      # E-0181: table stored TRANSPOSED per (layer, head) block: [col][row], row (dim 0) contiguous
        psi = tl.load(PT + tidx).to(tl.uint32, bitcast=True)
    dd = _dith(1, tp, 0, key, psi)
    x = (rr * ccv[None, :]) * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0)
    return x, psi


@triton.jit
def _pack(off, CODES, C32, cbase, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr):
    RB: tl.constexpr = (V * BC) // 8
    if WP:
        RW: tl.constexpr = RB // 4
        wb = cbase // 4
        if BC == 6 or BC == 3:
            NPH: tl.constexpr = 48 // BC
            G: tl.constexpr = CB // (2 * NPH)
            g = cb * G + tl.arange(0, G)
            sh = (tl.arange(0, NPH) * BC).to(tl.int64)
            h = tl.sum(tl.reshape(off.to(tl.int64), [K, G, 2, NPH]) << sh[None, None, None, :], 3)   # [K, G, 2] 48-bit halves
            h0, h1 = tl.split(h)
            w0 = h0 & 4294967295
            w1 = ((h0 >> 32) | ((h1 & 65535) << 16)) & 4294967295
            w2 = (h1 >> 16) & 4294967295
            p = C32 + wb + kk[:, None] * RW + g[None, :] * 3
            tl.store(p, w0.to(tl.uint32).to(tl.int32, bitcast=True)); tl.store(p + 1, w1.to(tl.uint32).to(tl.int32, bitcast=True))
            tl.store(p + 2, w2.to(tl.uint32).to(tl.int32, bitcast=True))
        else:
            PER: tl.constexpr = 32 // BC
            G: tl.constexpr = CB // PER
            g = cb * G + tl.arange(0, G)
            sh = tl.arange(0, PER) * BC
            w = tl.sum(tl.reshape(off.to(tl.uint32), [K, G, PER]) << sh[None, None, :].to(tl.uint32), 2)
            tl.store(C32 + wb + kk[:, None] * RW + g[None, :], w.to(tl.int32, bitcast=True))
    else:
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


@triton.jit
def _enc(x, w, rfv, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, BC: tl.constexpr,
         FD: tl.constexpr, DX: tl.constexpr, WP: tl.constexpr, RC: tl.constexpr, DM: tl.constexpr = 0, te=0, seedv=0, kbase=0, psi=None):
    """gdn126._enc_d with DX / WP; RC = 1: the row factor is NOT stored here (step stores it after the last block)."""
    qmax: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    ww = (w * w)[:, None]
    if BC == 2:
        ax = tl.abs(x)
        mg = tl.sum(ax, 1) * (1.0 / 32)
        rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w)))
        rr = rg[:, None]
    else:
        rr = rfv[:, None]
    y0 = _div(x, rr, tl.div_rn(1.0, rr), DX & 1, FD)
    c0 = _half(tl.div_rn(tl.max(tl.abs(y0), 0), qmax))
    z = _codes_c(_div(y0, c0[None, :], tl.div_rn(1.0, c0)[None, :], (DX >> 1) & 1, FD), BC, qmax)
    vq = rr * z
    num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
    c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
    if DM and BC == 2:      # E-0170: dithered level of y = x / (rr c) (0 where the step is 0): nearest of {-3, -1, 1, 3} to y + 2 d
        key = ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32)
        dd = _dith(DM, te, seedv, key, psi)
        sst = rr * c[None, :]
        yy = tl.where(sst != 0, tl.div_rn(x, sst), 0.0)
        z = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)
    else:
        z = _codes_c(_div(y0, c[None, :], tl.div_rn(1.0, c)[None, :], (DX >> 2) & 1, FD), BC, qmax)
    if BC == 2:
        off = ((z + 3.0) * 0.5).to(tl.int32)
    else:
        off = (z + qmax).to(tl.int32)
    _pack(off, CODES, C32, cbase, kk, cc_, cb, K, V, CB, BC, WP)
    if BC == 2:
        tl.store(AUX + abase + kk * (V // 32) + cb, rg.to(tl.float16))
        tl.store(AUX + abase + K * V // 32 + cc_, c.to(tl.float16))
    else:
        if not RC:
            if cb == 0:
                tl.store(AUX + abase + kk, rfv.to(tl.float16))
        tl.store(AUX + abase + K + cc_, c.to(tl.float16))


@triton.jit(do_not_specialize=['PS'])
def _sts(Qp, Kp, Vp, Gp, Bp, O, META, CODES, C32, AUX, AUX32, NB, NA, QP, QPS, QV, QVS, X, HL, Wt, MODE, scale,
         H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
         L2: tl.constexpr, CB: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, QSH: tl.constexpr = 1, CHK: tl.constexpr = 0,
         FQ: tl.constexpr = 0, FD: tl.constexpr = 0, DX: tl.constexpr = 0, WP: tl.constexpr = 0, RC: tl.constexpr = 0, MSEL: tl.constexpr = -1, SP: tl.constexpr = 0, DM: tl.constexpr = 0, TT=None, SB=None, LY=0, PT=None, PS=1):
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
    NBK = V // CB
    if DM:      # E-0170: encode count of this row (uint32), previous count for the decode, sequence seed, key base (layer, head)
        te = tl.load(TT + r).to(tl.uint32); tp = te - 1; seedv = tl.load(SB + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    else:
        te = 0; tp = 0; seedv = 0; kbase = 0
    if MSEL >= 0:      # p10 K3-LS20: only rows whose mode (MODE[r]: 0 = fp32 phase, 1 = S plan) equals MSEL run; the others loop 0 times
        NBK = tl.where(tl.load(MODE + r) == MSEL, V // CB, 0)
    if BC == 32:
        a32 = abase // 2
        for cb in range(0, NBK):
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
            if SP:
                omk = tl.zeros([K, CB], tl.float32)
        for cb in range(0, NBK):
            cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
            if DM == 1 and BC == 2:      # E-0171: psi computed once (or read from the table), in the decode, reused by the encode of the same block
                x, psi = _dec_q(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, WP, tp, kbase, PT, PS)
            else:
                x = _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, WP, DM if BC == 2 else 0, tp, seedv, kbase)
                psi = None
            v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)
            Vb = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None]
            t = tl.sum(k[:, None] * x, 0)
            if FQ and BC != 16:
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
                if CHK == 2:
                    tl.store(X + xbase + off2, x)
                elif CHK == 3:
                    tl.store(X + xbase + off2, t[None, :] + tl.zeros([K, CB], tl.float32))
                elif CHK == 5:
                    tl.store(X + xbase + off2, k[:, None] + tl.zeros([K, CB], tl.float32))
                elif CHK == 6:
                    tl.store(X + xbase + off2, k[:, None] * x)
                elif CHK == 4:
                    tl.store(X + xbase + off2, tl.expand_dims(a * (x - bk[:, None] * t[None, :])[:, 0:1].to(tl.float32) , 1) if False else (a * (x - bk[:, None] * t[None, :])))
                elif CHK:
                    tl.store(X + xbase + off2, om)
                _enc(om, tl.load(Wt + h * K + kk), om, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, FD, DX, WP, 0, DM, te, seedv, kbase, psi)
            else:
                if CHK or not RC:
                    tl.store(X + xbase + off2, om)
                rs = rs + tl.sum(tl.abs(om), 1)
                if SP:
                    omk = om
        if BC != 16 and BC != 2:
            tl.debug_barrier()
            rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
            if SP:        # p10: CB == V, one block: O' stays in registers, the row factor is the K-wise sum over the whole V extent, codes are read once
                if NBK > 0:
                    _enc(omk, w, rfv, CODES, C32, AUX, cbase, abase, kk, tl.arange(0, CB), 0, K, V, CB, BC, FD, DX, WP, 1)
                    tl.debug_barrier()
                    tl.store(AUX + abase + kk, rfv.to(tl.float16))
            for cb in range(0, 0 if SP else NBK):
                cc_ = cb * CB + tl.arange(0, CB)
                if RC:
                    x2 = _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, WP)
                    Vb2 = tl.load(QV + qr[:, None] * V + cc_[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + qr)[:, None]
                    # k reloaded (same ops -> same values): reusing k / bk here trips Triton's RemoveLayoutConversions (dominance error, CHK = 0)
                    kx = tl.load(Kp + hk * K + kk).to(tl.float32)
                    if L2:
                        kx = kx * (1.0 / tl.sqrt(tl.sum(kx * kx, 0) + 1e-6))
                    bkx = beta * kx
                    t2 = tl.sum(kx[:, None] * x2, 0)
                    om1 = a * (x2 - bkx[:, None] * t2[None, :])
                    v02 = tl.sum(tl.where(jj[:, None] == 0, Vb2, 0.0), 0)
                    om2 = om1 + r0[:, None] * v02[None, :]
                else:
                    om2 = tl.load(X + xbase + kk[:, None] * V + cc_[None, :])
                _enc(om2, w, rfv, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, FD, DX, WP, RC)
            if RC and not SP:
                tl.debug_barrier()
                tl.store(AUX + abase + kk, rfv.to(tl.float16))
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


VARS = dict(base={}, sp=dict(sp=1, rc=1, wp=1, fq=1, fd=1), spdx=dict(sp=1, rc=1, wp=1, dx=1, fq=1), rc=dict(rc=1), dx=dict(dx=1), wp=dict(wp=1), rcwp=dict(rc=1, wp=1), rcdxwp=dict(rc=1, dx=1, wp=1),
            fd=dict(fd=1), fq=dict(fq=1), fqfd=dict(fq=1, fd=1), rcwpfqfd=dict(rc=1, wp=1, fq=1, fd=1), rcdxwpfq=dict(rc=1, dx=1, wp=1, fq=1),
            dxfq=dict(dx=1, fq=1))


@triton.jit
def _psi_fill(PT, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    blk = i // 16384; rem = i % 16384
    key = (blk * 16384 + (rem % 128) * 128 + rem // 128).to(tl.uint32)      # entry (blk, col c = rem // 128, row k = rem % 128) holds psi(key = blk * 16384 + k * 128 + c)
    tl.store(PT + i, _hash32(_hash32(key) ^ 2769747969), mask=i < n)


_PT = {}


def _pt(dev):
    """E-0171: table psi[key], key = ((layer * 64 + head) * 128 + i) * 128 + j: 24 x 64 x 128 x 128 uint32 = 100.7 MB, constant (not per-sequence state), same two-round hash as in the kernel"""
    if dev not in _PT:
        n = 24 * 64 * 128 * 128; t = torch.empty(n, dtype=torch.int32, device=dev)
        _psi_fill[((n + 1023) // 1024,)](t, n, BLOCK=1024); _PT[dev] = t
    return _PT[dev]


if os.environ.get('E171_PT') == '1' and torch.cuda.is_available():
    _pt(torch.device('cuda', torch.cuda.current_device()))      # allocated before any CUDA-graph capture


# E-0171: Markstein sites per bit class and dither mode: {class: {dm: mask}} (json, env E171_DX); mask bit 1 = x / rr, 2 = y0 / c0, 4 = y0 / c (see _enc); only masks verified bit-equal are set by the launcher
DXC = {int(c): {int(m): int(v) for m, v in d.items()} for c, d in json.loads(os.environ.get('E171_DX', '{}')).items()}


def per_from(auto):
    """{class: [variant name, nw]} (bench126s 'auto_*') -> per-class switch dicts for step(per=...)."""
    import os as _os
    per = {int(c): dict(dict(VARS[v], nw=int(n)), **({"rc": 0} if _os.environ.get("E163_RC0") == "1" and VARS[v].get("rc") else {})) for c, (v, n) in auto.items()}
    if _os.environ.get("E168_QUOT") == "1":      # E-0168: reference arithmetic (IEEE quotients) in the state codec; speed variants that change codes are OFF
        for c in per: per[c] = dict(per[c], fd=0, dx=0)
    return per


def step(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, NW=4, only=None, chk=False, fq=0, fd=0, dx=0, wp=0, rc=0, nw=None, per=None, mode=None, msel=-1, qsh=1, sp=0, dm=0, tt=None, sb=None, ly=0):
    """one GDN layer call, one _sts launch per bit class. nw = {class: num_warps} overrides NW per class;
    per = {class: dict(rc, dx, wp, fq, fd, nw)} overrides every switch per class (class-specialised kernels)."""
    a32 = d['aux'].view(torch.float32)
    if wp or (per and any(z.get('wp') for z in per.values())):
        assert L.NB % 4 == 0 and all(co % 4 == 0 for _, co, _, _, _ in L.heads) and d['codes'].is_contiguous(), 'WP needs 4-byte aligned code rows'
        c32 = d['codes'].view(torch.int32)
    else:
        c32 = a32
    for c, hl in cls:
        if only is not None and c != only: continue
        nc = hl.numel(); w_ = (nw or {}).get(c, NW)
        if per and c in per:
            z = per[c]; w_ = z.get('nw', w_)
            _sts[(m * nc,)](qc, kc, vc, gc, bc, o, L.meta, d['codes'], c32, d['aux'], a32, L.NB, L.NA, d['qp'], d['qps'], d['qv'], d['qvs'], X, hl, L.w, (mode if mode is not None else L.meta), DK ** -0.5,
                            H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=l2, CB=(128 if z.get('sp', 0) and c in (3, 4, 6, 8) else 32), NC=nc, BC=c, CHK=int(chk), FQ=z.get('fq', 0), FD=z.get('fd', 0),
                            DX=DXC.get(c, {}).get(dm, z.get('dx', 0)), WP=z.get('wp', 0) if c < 16 else 0, RC=z.get('rc', 0), MSEL=msel, QSH=qsh, SP=int(bool(z.get('sp', 0)) and c in (3, 4, 6, 8)), DM=(dm if c == 2 else 0), TT=tt, SB=sb, LY=ly, PS=1, PT=(_pt(a32.device) if (dm == 1 and c == 2 and os.environ.get('E171_PT') == '1') else None), num_warps=w_, enable_fp_fusion=False)
            continue
        _sts[(m * nc,)](qc, kc, vc, gc, bc, o, L.meta, d['codes'], c32, d['aux'], a32, L.NB, L.NA, d['qp'], d['qps'], d['qv'], d['qvs'], X, hl, L.w, (mode if mode is not None else L.meta), DK ** -0.5,
                        H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=l2, CB=(128 if sp and c in (3, 4, 6, 8) else 32), NC=nc, BC=c, CHK=int(chk), FQ=fq, FD=fd, DX=DXC.get(c, {}).get(dm, dx), WP=wp if c < 16 else 0,
                        RC=rc, MSEL=msel, QSH=qsh, SP=int(bool(sp) and c in (3, 4, 6, 8)), DM=(dm if c == 2 else 0), TT=tt, SB=sb, LY=ly, PS=1, PT=(_pt(a32.device) if (dm == 1 and c == 2 and os.environ.get('E171_PT') == '1') else None), num_warps=w_, enable_fp_fusion=False)
    return o
