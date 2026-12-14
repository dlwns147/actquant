"""E-0126 p6 step 1: _attn_split_p = engine98t._attn_split_t with the K / V word + scale loads of tile n+1 issued before tile n's arithmetic
(register prefetch; same ops on the same values -> bitwise equal). Fast path wk == wv == W0 (constexpr, 2 / 4 / 8); other widths -> engine98t kernel
(host decides: all rows of the layer uniform width, meta read once on host at build, not per step).
  python attn126p.py bench [w=2]   microbench + bitwise check vs _attn_split_t"""
import os, sys
import triton, triton.language as tl

@triton.jit
def _lk(AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, W: tl.constexpr):
    PER: tl.constexpr = 32 // W; NWD: tl.constexpr = BT // PER
    n1 = NKV * D * T * W // 8; n2 = NKV * D * (T // GQ) * 2; TW = T * W // 32
    j = tl.arange(0, NWD)
    wd = tl.load(AK32 + rb32 + h * D * TW + d[:, None] * TW + (t0 // PER + j)[None, :])
    sidx = rbbf + n1 // 2 + h * D * (T // GQ) + d * (T // GQ) + t0 // GQ
    return wd, tl.load(AKbf + sidx), tl.load(AKbf + sidx + n2 // 2)

@triton.jit
def _dk(wd, mx, mn, inv, D: tl.constexpr, BT: tl.constexpr, W: tl.constexpr):
    PER: tl.constexpr = 32 // W; sh = tl.arange(0, PER) * W
    c = tl.reshape((wd[:, :, None] >> sh[None, None, :]) & ((1 << W) - 1), [D, BT])
    mxf = mx.to(tl.float32); mnf = mn.to(tl.float32)
    s = tl.maximum((mxf - mnf) * inv, 1e-10)
    return (c.to(tl.float32) * s[:, None] + mnf[:, None]).to(tl.bfloat16).to(tl.float32)

@triton.jit
def _lv(AV32, AVbf, rb32, rbbf, h, T, t, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, W: tl.constexpr):
    DW: tl.constexpr = D * W // 32; NG: tl.constexpr = D // GQ
    n1 = NKV * D * T * W // 8; n2 = NKV * D * (T // GQ) * 2
    jw = tl.arange(0, DW); g = tl.arange(0, NG)
    wd = tl.load(AV32 + rb32 + h * T * DW + t[:, None] * DW + jw[None, :])
    sidx = rbbf + n1 // 2 + h * T * NG + t[:, None] * NG + g[None, :]
    return wd, tl.load(AVbf + sidx), tl.load(AVbf + sidx + n2 // 2)

@triton.jit
def _dv(wd, mx, mn, inv, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, W: tl.constexpr):
    PER: tl.constexpr = 32 // W; NG: tl.constexpr = D // GQ; sh = tl.arange(0, PER) * W
    c = tl.reshape((wd[:, :, None] >> sh[None, None, :]) & ((1 << W) - 1), [BT, D])
    mxf = mx.to(tl.float32); mnf = mn.to(tl.float32)
    s = tl.maximum((mxf - mnf) * inv, 1e-10)
    sb = tl.reshape(tl.broadcast_to(s[:, :, None], [BT, NG, GQ]), [BT, D]); mb = tl.reshape(tl.broadcast_to(mnf[:, :, None], [BT, NG, GQ]), [BT, D])
    return (c.to(tl.float32) * sb + mb).to(tl.bfloat16).to(tl.float32)

@triton.jit
def _attn_split_p(Qp, AK32, AKbf, AV32, AVbf, META, DONE, MO, LO, OO, rowk, rowv, scale, inv, NST,
                  NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, SPL: tl.constexpr, GQ: tl.constexpr,
                  PREC: tl.constexpr, W: tl.constexpr):
    pid = tl.program_id(0); sp = tl.program_id(1)
    r = pid // NKV; h = pid % NKV
    done = tl.load(DONE + r).to(tl.int32)
    if sp * SPL < done:
        T = tl.load(META + r * 3 + 2)
        t_end = tl.minimum(done, sp * SPL + SPL)
        rr = tl.arange(0, RP); d = tl.arange(0, D)
        q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
        m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
        r64 = r.to(tl.int64)
        rk32 = r64 * rowk; rkbf = r64 * rowk * 2; rv32 = r64 * rowv; rvbf = r64 * rowv * 2
        t0 = sp * SPL
        kw, kx, kn = _lk(AK32, AKbf, rk32, rkbf, h, T, t0, d, NKV, D, GQ, BT, W)
        vw, vx, vn = _lv(AV32, AVbf, rv32, rvbf, h, T, t0 + tl.arange(0, BT), NKV, D, GQ, W)
        for t0 in range(sp * SPL, t_end, BT):
            tn = tl.where(t0 + BT < t_end, t0 + BT, t0)
            kw2, kx2, kn2 = _lk(AK32, AKbf, rk32, rkbf, h, T, tn, d, NKV, D, GQ, BT, W)
            vw2, vx2, vn2 = _lv(AV32, AVbf, rv32, rvbf, h, T, tn + tl.arange(0, BT), NKV, D, GQ, W)
            k = _dk(kw, kx, kn, inv, D, BT, W)
            s = tl.dot(q, k, input_precision=PREC) * scale
            mnew = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
            v = _dv(vw, vx, vn, inv, D, GQ, BT, W)
            l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, v, input_precision=PREC); m = mnew
            kw, kx, kn, vw, vx, vn = kw2, kx2, kn2, vw2, vx2, vn2
        o = (pid.to(tl.int64) * NST + sp) * RP + rr
        tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)

def attend_arena_p(qr, Ly, meta, done, lens, scaling, nsp, W):
    """engine98t.attend_arena_t with the split kernel replaced (W = uniform K / V width of the layer)."""
    import torch, engine98t as ET, engine98f as EF, engine98j as EJ
    MF_, Hh, D = qr.shape; nkv = Ly.nkv; R = Hh // nkv; RP = 16; WR = Ly.wk.shape[2]; G = EJ.KVG; PART = EJ.RING_PART
    qf = qr.contiguous(); nrp = WR // PART; nst = nsp + nrp
    MO = torch.empty(MF_ * nkv * nst * RP, device=qr.device, dtype=torch.float32); LO = torch.empty_like(MO)
    OO = torch.empty(MF_ * nkv * nst * RP, D, device=qr.device, dtype=torch.float32)
    ak, av = Ly.ak, Ly.av
    _attn_split_p[(MF_ * nkv, nsp)](qf, ak.view(torch.int32), ak.view(torch.bfloat16), av.view(torch.int32), av.view(torch.bfloat16), meta, done,
                                    MO, LO, OO, ak.shape[1] // 4, av.shape[1] // 4, float(scaling), EF._INV[W], nst,
                                    NKV=nkv, D=D, R=R, RP=RP, BT=ET.BT, SPL=EF.SPLIT, GQ=G, PREC=ET.PREC, W=W, num_warps=ET.NW, enable_fp_fusion=False)
    ET._attn_ring_t[(MF_ * nkv, nrp)](qf, Ly.wk, Ly.wv, done, lens, MO, LO, OO, float(scaling), nsp, nst,
                                      NKV=nkv, D=D, R=R, RP=RP, BT=32, WR=WR, PART=PART, PREC=ET.PREC, num_warps=4, num_stages=1, enable_fp_fusion=False)
    out = torch.empty(MF_, Hh, D, device=qr.device, dtype=torch.float32)
    EJ._attn_merge_j[(MF_ * nkv,)](MO, LO, OO, done, out, nsp, nst, NRP=nrp, NKV=nkv, D=D, R=R, RP=RP, SPL=EF.SPLIT, num_warps=4, enable_fp_fusion=False)
    return out

if __name__ == '__main__' and sys.argv[1] == 'bench':
    os.environ.setdefault('E93_MF', '512'); os.environ.setdefault('E98_KVG', '128')
    import engine98y                       # noqa: F401
    import engine98t as ET, engine98f as EF, packed98 as P
    import torch, types
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    MF, nkv, D, Tc, R_ = P.MF, 4, 256, 16384, 4; dev = 'cuda'; torch.manual_seed(0)
    e = types.SimpleNamespace(probe={0: dict(kind='static', bk=w, bv=w)}, nkv=nkv, hd=D, dev=dev, capture=None); Ly = P.ArenaLayer(e, 0, Tc)
    for a in (Ly.ak, Ly.av): a.copy_(torch.randint(0, 256, a.shape, dtype=torch.uint8, device=dev))
    for role in 'KV':
        for r in range(MF):
            c, mx, mn = Ly.view(r, role, w, Tc); mx.copy_(torch.rand(mx.shape, device=dev).to(torch.bfloat16) + 1); mn.copy_(-torch.rand(mn.shape, device=dev).to(torch.bfloat16))
    q = torch.randn(MF, nkv * R_, D, device=dev)
    dn = torch.full((MF,), 12000, dtype=torch.long, device=dev) - torch.randint(0, 256, (MF,), device=dev); ln = dn - 1
    meta = torch.tensor([[w, w, Tc]] * MF, dtype=torch.int32, device=dev); nsp = (Tc + EF.SPLIT - 1) // EF.SPLIT
    def tm(f):
        f(); torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); t = torch.cuda.Event(enable_timing=True); s.record()
        for _ in range(10): f()
        t.record(); torch.cuda.synchronize(); return s.elapsed_time(t) / 10
    o0 = ET.attend_arena_t(q, Ly, meta, dn, ln, 0.0625, nsp); t0_ = tm(lambda: ET.attend_arena_t(q, Ly, meta, dn, ln, 0.0625, nsp))
    o1 = attend_arena_p(q, Ly, meta, dn, ln, 0.0625, nsp, w); t1_ = tm(lambda: attend_arena_p(q, Ly, meta, dn, ln, 0.0625, nsp, w))
    print(f'w{w} _attn_split_t {t0_:.3f} ms | _attn_split_p {t1_:.3f} ms | bitwise {bool(torch.equal(o0, o1))} maxdiff {float((o0 - o1).abs().max()):.2e}', flush=True)
