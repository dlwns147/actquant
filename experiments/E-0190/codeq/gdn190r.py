"""E-0190 stage 1 gdn190r: read-shaped rounding (RSR) as a post-pass kernel behind the deployed state kernel (gdn126s, imported, not edited).
The deployed kernel does the whole step of an RSR row as for an HX row: decode, read, O' = om, fit of rf and c, codes, queue. It leaves om in the fp32 scratch X (CHK = 1).
This kernel then walks the 128 key rows of every (row, value head) whose MODE is >= 2 and re-chooses each code between the stored one and the level on the other side of om, on the
stored rf, c and the quad phase of the same encode (TT). It writes the code words of the head and nothing else: aux, queue, output and every other row are not touched.
Rule = replay190.candidates + replay190.rsr, operation by operation (fp32):
  e0 = dec(z) - x, z' = z +- u towards x, e1 = dec(z') - x, ok = z' legal;  D = e1^2 - e0^2, dl = e1 - e0
  switch iff ok and (z.u_j) (2 lam dl) + (max(D, 0) + lam D |u_j|^2) < 0;   e = e0 + dl or e0;   z <- z + e u_j
  z.u_j is summed from component 0 to 7 and z is updated with one fused multiply-add per component: both as torch does on the CPU (test190s1.py), so the codes can be compared exactly.
UT [2, H, K, 9] of the layer: MODE - 2 = 0 RSR-W | 1 FLIP; columns 0..7 = U[j] sqrt(w), column 8 = their squared norm (tables of fit190all.py).
ST [MF, H, 3]: per (row, head), added up over the writes: share of codes changed, sum e0^2 (the deployed rounding of the same om), sum e^2 (the chosen one)."""
import torch
import triton
import triton.language as tl
from gdn126s import _dith, _pack, _unpack

R = 8


@triton.jit
def _rsr(CODES, C32, AUX, X, META, HL, MODE, TT, UT, ST, NB, NA, LAM, LY,
         H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr):
    i = tl.program_id(0)
    r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h
    md = tl.load(MODE + r)
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    cc_ = tl.arange(0, V)
    te = tl.load(TT + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    ub = ((md - 2) * H + h) * K * 9
    NJ = tl.where(md >= 2, K, 0)
    qm: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    du: tl.constexpr = 2.0 if BC == 2 else 1.0
    if BC == 2:
        c = tl.load(AUX + abase + K * V // 32 + cc_).to(tl.float32)
    else:
        c = tl.load(AUX + abase + K + cc_).to(tl.float32)
    z0 = tl.zeros([V], tl.float32); z1 = tl.zeros([V], tl.float32); z2 = tl.zeros([V], tl.float32); z3 = tl.zeros([V], tl.float32)
    z4 = tl.zeros([V], tl.float32); z5 = tl.zeros([V], tl.float32); z6 = tl.zeros([V], tl.float32); z7 = tl.zeros([V], tl.float32)
    nf = tl.zeros([V], tl.float32); s0 = tl.zeros([V], tl.float32); s1 = tl.zeros([V], tl.float32)
    for j in range(0, NJ):
        x = tl.load(X + xbase + j * V + cc_)
        kj = tl.arange(0, 1) + j
        code = tl.reshape(_unpack(CODES, C32, cbase, kj, cc_, 0, 1, V, V, BC, 1), [V])
        if BC == 2:
            rr = tl.load(AUX + abase + j * (V // 32) + cc_ // 32).to(tl.float32)
            z = code * 2 - 3
        else:
            rr = tl.load(AUX + abase + j).to(tl.float32)
            z = code - qm
        sp = rr * c
        if BC == 2 and DM:
            key = ((kbase + j) * 128 + cc_).to(tl.uint32)
            dd = _dith(DM, te, 0, key)
            e0 = sp * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0) - x
        else:
            e0 = sp * z - x
        zn = z + du * tl.where((e0 < 0) == (sp > 0), 1.0, -1.0)
        if BC == 2 and DM:
            e1 = sp * tl.minimum(tl.maximum(zn - 2 * dd, -3.0), 3.0) - x
        else:
            e1 = sp * zn - x
        ok = (tl.abs(zn) <= qm) & (sp != 0) & (e0 != 0)
        D = e1 * e1 - e0 * e0; dl = e1 - e0
        b = UT + ub + j * 9
        u0 = tl.load(b); u1 = tl.load(b + 1); u2 = tl.load(b + 2); u3 = tl.load(b + 3); u4 = tl.load(b + 4); u5 = tl.load(b + 5); u6 = tl.load(b + 6); u7 = tl.load(b + 7); un = tl.load(b + 8)
        dot = z0 * u0; dot = dot + z1 * u1; dot = dot + z2 * u2; dot = dot + z3 * u3; dot = dot + z4 * u4; dot = dot + z5 * u5; dot = dot + z6 * u6; dot = dot + z7 * u7
        f = ok & ((dot * ((2 * LAM) * dl) + (tl.maximum(D, 0.0) + (LAM * D) * un)) < 0)
        e = tl.where(f, e0 + dl, e0)
        z0 = tl.fma(e, u0, z0); z1 = tl.fma(e, u1, z1); z2 = tl.fma(e, u2, z2); z3 = tl.fma(e, u3, z3)
        z4 = tl.fma(e, u4, z4); z5 = tl.fma(e, u5, z5); z6 = tl.fma(e, u6, z6); z7 = tl.fma(e, u7, z7)
        nf = nf + tl.where(f, 1.0, 0.0); s0 = s0 + e0 * e0; s1 = s1 + e * e
        zz = tl.where(f, zn, z)
        if BC == 2:
            off = ((zz + 3.0) * 0.5).to(tl.int32)
        else:
            off = (zz + qm).to(tl.int32)
        _pack(tl.reshape(off, [1, V]), CODES, C32, cbase, kj, cc_, 0, 1, V, V, BC, 1)
    sb = ST + pid * 3; live = md >= 2
    a0 = tl.load(sb, mask=live, other=0.0); a1 = tl.load(sb + 1, mask=live, other=0.0); a2 = tl.load(sb + 2, mask=live, other=0.0)
    tl.store(sb, a0 + tl.sum(nf, 0) * (1.0 / (K * V)), mask=live); tl.store(sb + 1, a1 + tl.sum(s0, 0), mask=live); tl.store(sb + 2, a2 + tl.sum(s1, 0), mask=live)


def launches(L, d, X, mode, tt, ut, st, lam, ly, dm, K=128, V=128):
    """[(grid, args, kwargs)] of one layer, one per width class"""
    assert L.NB % 4 == 0 and all(co % 4 == 0 for _, co, _, _, _ in L.heads) and d['codes'].is_contiguous(), 'code rows must be 4-byte aligned'
    assert all(c in (2, 3, 4, 6, 8) for c, _ in L.xcls), 'RSR: every head must be a coded head'
    assert ut.shape == (2, L.H, K, R + 1) and ut.dtype == torch.float32 and ut.is_contiguous() and st.is_contiguous() and dm in (0, 1)
    m = mode.shape[0]; c32 = d['codes'].view(torch.int32)
    return [((m * hl.numel(),), (d['codes'], c32, d['aux'], X, L.meta, hl, mode, tt, ut, st, L.NB, L.NA, float(lam), int(ly)),
             dict(H=L.H, K=K, V=V, NC=hl.numel(), BC=c, DM=(dm if c == 2 else 0), num_warps=4, enable_fp_fusion=False)) for c, hl in L.xcls]


def step(*a, **k):
    for g, args, kw in launches(*a, **k): _rsr[g](*args, **kw)
