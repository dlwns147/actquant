"""E-0190 stage 1 gdn190b: BDR control (arXiv 2610.15709 Eq. 9, rounding rule only; replay190b layout 'BDR', bdr()) around the deployed state kernel (gdn126s, not edited). Rows with MODE = 4 only.
_pre  runs BEFORE the deployed launch: decodes the stored O (phase of the previous encode) and writes to scratch SD  s = a O  and  d = R_0 V_0^T - a (beta k (k^T O)).
_post runs AFTER it (deployed codes, rf, c stored; om in X): switches a code to the level on the other side of om iff that level is legal and
      (dec - s) d < 0,  |d| > eps Delta,  (alt - dec) d > 0;   Delta = u |rf c|, u = 2 at 2 bit, else 1.   It writes code words only. eps = inf never switches.
Elementwise: no table, no row loop. SD [2 (s, d), MF, H, K, V] fp32 is shared by all layers. ST as in gdn190r."""
import torch
import triton
import triton.language as tl
from gdn98k import _fp8
from gdn126s import _dec, _dith, _pack, _unpack

BDR = 4


@triton.jit
def _pre(Kp, Gp, Bp, META, CODES, C32, AUX, QP, QPS, QV, QVS, SO, DO, HL, MODE, TT, NB, NA, LY,
         H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr, L2: tl.constexpr, CB: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr):
    i = tl.program_id(0)
    r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2); kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    k = tl.load(Kp + (r * HK + h // REP) * K + kk).to(tl.float32)
    if L2:
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); bk = tl.load(Bp + pid).to(tl.float32) * k
    q0 = (r * M) * H + h
    P = tl.load(QP + q0 * K + kk).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + q0)
    Rc, Rs = _fp8(a * (P - bk * tl.sum(k * P, 0)), 0)
    r0 = Rc.to(tl.float32) * Rs
    tp = tl.load(TT + r).to(tl.uint32) - 1; kbase = ((LY * 64 + h) * 128).to(tl.uint32)
    NBK = tl.where(tl.load(MODE + r) == 4, V // CB, 0)
    for cb in range(0, NBK):
        cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
        x = _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, 1, DM, tp, tp, kbase)
        v0 = tl.load(QV + q0 * V + cc_).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + q0)
        t = tl.sum(k[:, None] * x, 0)
        tl.store(SO + xbase + off2, a * x)
        tl.store(DO + xbase + off2, r0[:, None] * v0[None, :] - a * (bk[:, None] * t[None, :]))


@triton.jit
def _post(CODES, C32, AUX, X, SO, DO, META, HL, MODE, TT, ST, NB, NA, EPS, LY,
          H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, NC: tl.constexpr, BC: tl.constexpr, DM: tl.constexpr):
    i = tl.program_id(0)
    r = i // NC; h = tl.load(HL + i % NC); pid = r * H + h
    co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2); kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co; xbase = pid.to(tl.int64) * K * V
    te = tl.load(TT + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32); live = tl.load(MODE + r) == 4
    NBK = tl.where(live, V // CB, 0)
    qm: tl.constexpr = 3.0 if BC == 2 else float((1 << (BC - 1)) - 1)
    du: tl.constexpr = 2.0 if BC == 2 else 1.0
    nf = tl.zeros([CB], tl.float32); s0 = tl.zeros([CB], tl.float32); s1 = tl.zeros([CB], tl.float32)
    for cb in range(0, NBK):
        cc_ = cb * CB + tl.arange(0, CB); off2 = kk[:, None] * V + cc_[None, :]
        x = tl.load(X + xbase + off2); s = tl.load(SO + xbase + off2); d = tl.load(DO + xbase + off2)
        code = _unpack(CODES, C32, cbase, kk, cc_, cb, K, V, CB, BC, 1)
        if BC == 2:
            sp = tl.load(AUX + abase + kk * (V // 32) + cb).to(tl.float32)[:, None] * tl.load(AUX + abase + K * V // 32 + cc_).to(tl.float32)[None, :]
            z = code * 2 - 3
        else:
            sp = tl.load(AUX + abase + kk).to(tl.float32)[:, None] * tl.load(AUX + abase + K + cc_).to(tl.float32)[None, :]
            z = code - qm
        if BC == 2 and DM:
            dd = _dith(DM, te, te, ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32))
            dec = sp * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0)
        else:
            dec = sp * z
        e0 = dec - x
        zn = z + du * tl.where((e0 < 0) == (sp > 0), 1.0, -1.0)
        if BC == 2 and DM:
            alt = sp * tl.minimum(tl.maximum(zn - 2 * dd, -3.0), 3.0)
        else:
            alt = sp * zn
        ok = (tl.abs(zn) <= qm) & (sp != 0) & (e0 != 0)
        f = ok & ((dec - s) * d < 0) & (tl.abs(d) > EPS * (du * tl.abs(sp))) & ((alt - dec) * d > 0)
        zz = tl.where(f, zn, z); e = tl.where(f, alt - x, e0)
        nf = nf + tl.sum(tl.where(f, 1.0, 0.0), 0); s0 = s0 + tl.sum(e0 * e0, 0); s1 = s1 + tl.sum(e * e, 0)
        if BC == 2:
            off = ((zz + 3.0) * 0.5).to(tl.int32)
        else:
            off = (zz + qm).to(tl.int32)
        _pack(off, CODES, C32, cbase, kk, cc_, cb, K, V, CB, BC, 1)
    sb = ST + pid * 3
    a0 = tl.load(sb, mask=live, other=0.0); a1 = tl.load(sb + 1, mask=live, other=0.0); a2 = tl.load(sb + 2, mask=live, other=0.0)
    tl.store(sb, a0 + tl.sum(nf, 0) * (1.0 / (K * V)), mask=live); tl.store(sb + 1, a1 + tl.sum(s0, 0), mask=live); tl.store(sb + 2, a2 + tl.sum(s1, 0), mask=live)


def _ck(L, d, sd, mode, dm):
    m = mode.shape[0]; assert L.NB % 4 == 0 and all(co % 4 == 0 for _, co, _, _, _ in L.heads) and d['codes'].is_contiguous() and all(c in (2, 3, 4, 6, 8) for c, _ in L.xcls) and dm in (0, 1)
    assert sd.shape == (2, m, L.H, 128, 128) and sd.dtype == torch.float32 and sd.is_contiguous(); return m, d['codes'].view(torch.int32)


def launches_pre(L, d, kc, gc, bc, sd, mode, tt, ly, dm, l2, Hk, M=8, K=128, V=128):
    m, c32 = _ck(L, d, sd, mode, dm)
    return [((m * hl.numel(),), (kc, gc, bc, L.meta, d['codes'], c32, d['aux'], d['qp'], d['qps'], d['qv'], d['qvs'], sd[0], sd[1], hl, mode, tt, L.NB, L.NA, int(ly)),
             dict(H=L.H, HK=Hk, REP=L.H // Hk, K=K, V=V, M=M, L2=bool(l2), CB=32, NC=hl.numel(), BC=c, DM=(dm if c == 2 else 0), num_warps=4, enable_fp_fusion=False)) for c, hl in L.xcls]


def launches_post(L, d, X, sd, mode, tt, st, eps, ly, dm, K=128, V=128):
    m, c32 = _ck(L, d, sd, mode, dm); assert st.is_contiguous()
    return [((m * hl.numel(),), (d['codes'], c32, d['aux'], X, sd[0], sd[1], L.meta, hl, mode, tt, st, L.NB, L.NA, float(eps), int(ly)),
             dict(H=L.H, K=K, V=V, CB=32, NC=hl.numel(), BC=c, DM=(dm if c == 2 else 0), num_warps=4, enable_fp_fusion=False)) for c, hl in L.xcls]


def pre(*a, **k):
    for g, args, kw in launches_pre(*a, **k): _pre[g](*args, **kw)


def post(*a, **k):
    for g, args, kw in launches_post(*a, **k): _post[g](*args, **kw)
