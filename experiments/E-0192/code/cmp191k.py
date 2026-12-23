# E-0192 copy of E-0191/code/cmp191k.py: slot bh = scalar decay (g-1)M0, slot ch = erasure along the key -g b kk'M0 (was: whole decay change, entering write)
"""cmp191k.py: kernels of the pre-distorted write (cmp191.py); the deployed kernels gdn126s and gdn190r are imported, not edited. Order in one layer step:
  m0    BEFORE the deployed launch: decode of the stored codes (phase TT - 1 at 2 bit) -> scratch Y = M0
  (deployed launch with CHK = 1: X = T, codes = nearest level of T on the scales rf, c fitted to T)
  comp  X' = T + clip(ah M0 + bh (A - M0) + ch (T - A), +-KAP steps of the stored grid),  A = g (M0 - beta k k'M0);  X := X', codes := the deployed rounding rule (nearest; quad phase TT at 2 bit)
        applied to X' on the scales already stored; an element with X' == T keeps its code (so zero constants write back the same words)
        GUARD: if <dec', T> > (1 + TAU) <T, T> the head keeps X = T and its deployed codes in this write
  (then gdn190r._rsr, unchanged, moves codes by at most one level around X')
Only rows with MODE >= 2 run. Aux (scales), queue, output are never written.
CS [MF, H, 5] sums over the writes: writes, guard hits, share of codes changed by comp, sum corr^2, sum <dec' - dec, corr>, corr = X' - T (last / fourth = share of the correction the grid lets through, before RSR)"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from gdn126s import _dec, _dith, _pack, _unpack


@triton.jit
def _m0(CODES, C32, AUX, Y, META, HL, MODE, TT, NB, NA, LY, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr):
    i = tl.program_id(0); r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h; kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + tl.load(META + h * 4 + 2); cbase = r.to(tl.int64) * NB + tl.load(META + h * 4 + 1); yb = pid.to(tl.int64) * K * V
    tp = tl.load(TT + r).to(tl.uint32) - 1; kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    for cb in range(0, tl.where(tl.load(MODE + r) >= 2, V // 32, 0)):
        cc_ = cb * 32 + tl.arange(0, 32)
        tl.store(Y + yb + kk[:, None] * V + cc_[None, :], _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, 32, BC, 1, DM, tp, tp, kbase))


@triton.jit
def _block(CODES, C32, AUX, X, Y, k, a, bk, f, ah, bh, ch, KAP, cbase, abase, xb, kbase, te, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr):
    """one block of 32 columns -> (T, X', stored level, new level, decoded stored, decoded new); f = 0 switches the correction off exactly"""
    qm: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    off = kk[:, None] * V + cc_[None, :]
    x = tl.load(X + xb + off); m = tl.load(Y + xb + off)
    t = tl.sum(k[:, None] * m, 0)
    am = a * (m - bk[:, None] * t[None, :])
    code = _unpack(CODES, C32, cbase, kk, cc_, cb, K, V, 32, BC, 1)
    if BC == 2:
        z0 = code * 2 - 3
        rr = tl.load(AUX + abase + kk[:, None] * (V // 32) + (cc_ // 32)[None, :]).to(tl.float32); c = tl.load(AUX + abase + K * V // 32 + cc_).to(tl.float32)
        lim = 2 * KAP
    else:
        z0 = code - qm
        rr = tl.load(AUX + abase + kk).to(tl.float32)[:, None]; c = tl.load(AUX + abase + K + cc_).to(tl.float32)
        lim = KAP
    sp = rr * c[None, :]
    cap = lim * tl.abs(sp)
    corr = f * tl.minimum(tl.maximum(ah * m + bh * ((a - 1.0) * m) + ch * (am - a * m), -cap), cap)
    xn = x + corr
    if BC == 2 and DM:
        dd = _dith(DM, te, 0, ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32))
        yy = tl.where(sp != 0, tl.div_rn(xn, sp), 0.0)
        z1 = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)
        z1 = tl.where(xn == x, z0, z1)
        d0 = sp * tl.minimum(tl.maximum(z0 - 2 * dd, -3.0), 3.0); d1 = sp * tl.minimum(tl.maximum(z1 - 2 * dd, -3.0), 3.0)
    else:
        yy = tl.div_rn(tl.div_rn(xn, rr), c[None, :])
        if BC == 2:
            z1 = tl.where(yy >= 0, 1.0, -1.0) * tl.where(tl.abs(yy) >= 2, 3.0, 1.0)
        else:
            z1 = tl.minimum(tl.maximum(libdevice.rint(yy), -qm), qm)
        z1 = tl.where(xn == x, z0, z1)
        d0 = sp * z0; d1 = sp * z1
    return x, xn, z0, z1, d0, d1


@triton.jit
def _comp(CODES, C32, AUX, X, Y, Kp, Gp, Bp, CO, CS, META, HL, MODE, TT, NB, NA, KAP, TAU, LY,
          H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr, L2: tl.constexpr):
    qm: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    i = tl.program_id(0); r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h; kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + tl.load(META + h * 4 + 2); cbase = r.to(tl.int64) * NB + tl.load(META + h * 4 + 1); xb = pid.to(tl.int64) * K * V
    te = tl.load(TT + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32); live = tl.load(MODE + r) >= 2; NBK = tl.where(live, V // 32, 0)
    k = tl.load(Kp + (r * HK + h // REP) * K + kk).to(tl.float32)
    if L2:
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); bk = tl.load(Bp + pid).to(tl.float32) * k
    ah = tl.load(CO + h * 3); bh = tl.load(CO + h * 3 + 1); ch = tl.load(CO + h * 3 + 2)
    num = tl.zeros([K], tl.float32); den = tl.zeros([K], tl.float32); chg = tl.zeros([K], tl.float32); c2 = tl.zeros([K], tl.float32); ps = tl.zeros([K], tl.float32)
    for cb in range(0, NBK):
        cc_ = cb * 32 + tl.arange(0, 32)
        x, xn, z0, z1, d0, d1 = _block(CODES, C32, AUX, X, Y, k, a, bk, 1.0, ah, bh, ch, KAP, cbase, abase, xb, kbase, te, kk, cc_, cb, K, V, BC, DM)
        num += tl.sum(d1 * x, 1); den += tl.sum(x * x, 1); chg += tl.sum(tl.where(z1 != z0, 1.0, 0.0), 1); c2 += tl.sum((xn - x) * (xn - x), 1); ps += tl.sum((d1 - d0) * (xn - x), 1)
    hit = tl.sum(num, 0) > (1.0 + TAU) * tl.sum(den, 0)
    f = tl.where(hit, 0.0, 1.0)
    tl.debug_barrier()
    for cb in range(0, NBK):
        cc_ = cb * 32 + tl.arange(0, 32)
        x, xn, z0, z1, d0, d1 = _block(CODES, C32, AUX, X, Y, k, a, bk, f, ah, bh, ch, KAP, cbase, abase, xb, kbase, te, kk, cc_, cb, K, V, BC, DM)
        if BC == 2:
            off = ((z1 + 3.0) * 0.5).to(tl.int32)
        else:
            off = (z1 + qm).to(tl.int32)
        tl.debug_barrier()
        _pack(off, CODES, C32, cbase, kk, cc_, cb, K, V, 32, BC, 1)
        tl.store(X + xb + kk[:, None] * V + cc_[None, :], xn)
    sb = CS + pid * 5
    tl.store(sb, tl.load(sb) + tl.where(live, 1.0, 0.0)); tl.store(sb + 1, tl.load(sb + 1) + tl.where(live & hit, 1.0, 0.0)); tl.store(sb + 2, tl.load(sb + 2) + f * tl.sum(chg, 0) * (1.0 / (K * V)))
    tl.store(sb + 3, tl.load(sb + 3) + f * tl.sum(c2, 0)); tl.store(sb + 4, tl.load(sb + 4) + f * tl.sum(ps, 0))


def _common(L, d):
    assert L.NB % 4 == 0 and all(co % 4 == 0 for _, co, _, _, _ in L.heads) and d['codes'].is_contiguous(), 'code rows must be 4-byte aligned'; assert all(c in (2, 3, 4, 6, 8) for c, _ in L.xcls)
    return d['codes'].view(torch.int32)


def m0_launches(L, d, Y, mode, tt, ly, dm, K=128, V=128):
    c32 = _common(L, d); m = mode.shape[0]; assert Y.shape == (m, L.H, K, V) and Y.dtype == torch.float32
    return [((m * hl.numel(),), (d['codes'], c32, d['aux'], Y, L.meta, hl, mode, tt, L.NB, L.NA, int(ly)), dict(H=L.H, K=K, V=V, NC=hl.numel(), BC=c, DM=(dm if c == 2 else 0), num_warps=4, enable_fp_fusion=False)) for c, hl in L.xcls]


def comp_launches(L, d, X, Y, kc, gc, bc, co, cs, mode, tt, kap, tau, ly, dm, l2, Hk, K=128, V=128):
    """co [H, 3] = ah, bh, ch (fp32)"""
    c32 = _common(L, d); m = mode.shape[0]; assert co.shape == (L.H, 3) and co.dtype == torch.float32 and co.is_contiguous() and cs.shape == (m, L.H, 5) and cs.is_contiguous() and L.H % Hk == 0 and dm in (0, 1)
    return [((m * hl.numel(),), (d['codes'], c32, d['aux'], X, Y, kc, gc, bc, co, cs, L.meta, hl, mode, tt, L.NB, L.NA, float(kap), float(tau), int(ly)),
             dict(H=L.H, HK=Hk, REP=L.H // Hk, K=K, V=V, NC=hl.numel(), BC=c, DM=(dm if c == 2 else 0), L2=bool(l2), num_warps=4, enable_fp_fusion=False)) for c, hl in L.xcls]


def m0(*a, **k):
    for g, args, kw in m0_launches(*a, **k): _m0[g](*args, **kw)


def comp(*a, **k):
    for g, args, kw in comp_launches(*a, **k): _comp[g](*args, **kw)
