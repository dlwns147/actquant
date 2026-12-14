"""E-0126 p8: fused KV flush kernel. pack126._flush issued ~1,600 small eager kernels per decode step at JK128L16 (qpack = ~30 torch ops per role / width class /
layer, + index_puts): 51k GPU gaps of 5-100 us = 27 % of the window (p8-f5 trace). Here ONE Triton launch per (layer, role, width class) gathers the finished ring
tokens, quantises with the exact qpack arithmetic (fp32 group min / max, s = max((mx - mn) * float32(1 / (2^b - 1)), 1e-10) [torch scalar division = reciprocal multiply], c = clamp(rint((x - mn) / s), 0, 2^b - 1) [IEEE div,
round-half-even = torch.round], mx / mn rounded to bf16) and writes codes / mx / mn straight into the arena (K: groups of G = 128 tokens per channel, codes packed along tokens;
V: groups of 128 channels per token, codes packed along channels; b = 3: bit planes [lo(0..15), lo(16..31), hi(0..31)] per 32 values; b = 16: raw bf16 copy). Bytes must equal
pack126._put_batch / _put_heads (unit oracle: python fl126.py test). Env E126_FL=1 (default 1 once the oracle passed; 0 = pack126 eager path)."""
import os, sys
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

ON = os.environ.get('E126_FL', '1') == '1'
G = 128


@triton.jit
def _wordstore(c, base, ptr32, W: tl.constexpr, R: tl.constexpr):
    """c int32 codes [R, 128] -> packed int32 words at ptr32 + base[:, None] + j (base [R] int64)."""
    if W == 3:
        sh2 = tl.arange(0, 16) * 2
        lo = tl.sum(tl.reshape((c & 3).to(tl.uint32), [R, 8, 16]) << sh2.to(tl.uint32)[None, None, :], 2)          # [R, 8] = (group g, half) -> word 3g + half
        lo = tl.reshape(lo, [R, 4, 2])
        w0, w1 = tl.split(lo)
        sh1 = tl.arange(0, 32)
        hi = tl.sum(tl.reshape((c >> 2).to(tl.uint32), [R, 4, 32]) << sh1.to(tl.uint32)[None, None, :], 2)         # [R, 4]
        g = tl.arange(0, 4)
        p = ptr32 + base[:, None] + g[None, :] * 3
        tl.store(p, w0.to(tl.int32, bitcast=True)); tl.store(p + 1, w1.to(tl.int32, bitcast=True)); tl.store(p + 2, hi.to(tl.int32, bitcast=True))
    else:
        PER: tl.constexpr = 32 // W
        sh = tl.arange(0, PER) * W
        w = tl.sum(tl.reshape(c.to(tl.uint32), [R, 128 // PER, PER]) << sh.to(tl.uint32)[None, None, :], 2)
        j = tl.arange(0, 128 // PER)
        tl.store(ptr32 + base[:, None] + j[None, :], w.to(tl.int32, bitcast=True))


@triton.jit
def _quant(x, AX: tl.constexpr, W: tl.constexpr):
    """x fp32 tile, group along axis AX (128): returns (codes int32, mx, mn) with the qpack arithmetic."""
    mn = tl.min(x, AX); mx = tl.max(x, AX)
    qm: tl.constexpr = float((1 << W) - 1)
    INV: tl.constexpr = 1.0 / ((1 << W) - 1)        # torch: tensor / python scalar = tensor * float32(1 / scalar)
    s = tl.maximum((mx - mn) * INV, 1e-10)
    if AX == 0:
        q = tl.div_rn(x - mn[None, :], s[None, :])
    else:
        q = tl.div_rn(x - mn[:, None], s[:, None])
    c = tl.minimum(tl.maximum(libdevice.rint(q), 0.0), qm).to(tl.int32)
    return c, mx, mn


@triton.jit
def _kflush(RING, ROWS, D0, HL, CW, MXO, MNO, A32, ABF, rowa, n, WR, T, NKV: tl.constexpr, D: tl.constexpr, W: tl.constexpr, DB: tl.constexpr, NG: tl.constexpr):
    """K role: program (b, head-in-class, channel chunk); tokens d0 .. d0 + n (groups of 128) for DB channels."""
    b = tl.program_id(0); hi = tl.program_id(1); dc = tl.program_id(2)
    r = tl.load(ROWS + b).to(tl.int64); d0 = tl.load(D0 + b).to(tl.int32); h = tl.load(HL + hi).to(tl.int64)
    cw = tl.load(CW + h); mxo = tl.load(MXO + h); mno = tl.load(MNO + h)
    dd = dc * DB + tl.arange(0, DB)
    TW = T * W // 32
    for g in range(NG):
        tok = d0 + g * 128 + tl.arange(0, 128); pos = tok % WR
        x = tl.load(RING + ((r * NKV + h) * WR + pos[:, None]) * D + dd[None, :]).to(tl.float32)            # [128, DB]
        if W == 16:
            tl.store(ABF + r * rowa * 2 + cw + dd[None, :] * T + tok[:, None], x.to(tl.bfloat16))
        else:
            c, mx, mn = _quant(x, 0, W)
            ct = tl.trans(c)                                                                               # [DB, 128]
            base = r * rowa + cw + dd.to(tl.int64) * TW + (d0 + g * 128) * W // 32
            _wordstore(ct, base, A32, W, DB)
            sidx = r * rowa * 2 + dd.to(tl.int64) * (T // 128) + (d0 // 128 + g)
            tl.store(ABF + mxo + sidx, mx.to(tl.bfloat16)); tl.store(ABF + mno + sidx, mn.to(tl.bfloat16))


@triton.jit
def _vflush(RING, ROWS, D0, HL, CW, MXO, MNO, A32, ABF, rowa, n, WR, T, NKV: tl.constexpr, D: tl.constexpr, W: tl.constexpr, TB: tl.constexpr):
    """V role: program (b, head-in-class, token chunk of TB, channel group (128))."""
    b = tl.program_id(0); hi = tl.program_id(1); p2 = tl.program_id(2); dg = p2 % (D // 128); tc = p2 // (D // 128)
    r = tl.load(ROWS + b).to(tl.int64); d0 = tl.load(D0 + b).to(tl.int32); h = tl.load(HL + hi).to(tl.int64)
    cw = tl.load(CW + h); mxo = tl.load(MXO + h); mno = tl.load(MNO + h)
    tt = tc * TB + tl.arange(0, TB); tok = d0 + tt; pos = tok % WR
    cc = dg * 128 + tl.arange(0, 128)
    x = tl.load(RING + ((r * NKV + h) * WR + pos[:, None]) * D + cc[None, :]).to(tl.float32)                 # [TB, 128]
    if W == 16:
        tl.store(ABF + r * rowa * 2 + cw + tok.to(tl.int64)[:, None] * D + cc[None, :], x.to(tl.bfloat16))
    else:
        c, mx, mn = _quant(x, 1, W)
        DW: tl.constexpr = D * W // 32
        base = r * rowa + cw + tok.to(tl.int64) * DW + dg * (128 * W // 32)
        _wordstore(c, base, A32, W, TB)
        sidx = r * rowa * 2 + tok.to(tl.int64) * (D // 128) + dg
        tl.store(ABF + mxo + sidx, mx.to(tl.bfloat16)); tl.store(ABF + mno + sidx, mn.to(tl.bfloat16))


_TAB = {}


def tables(Ly, role, w, T):
    """{width: (head list [nh] int32, code offset [nkv] int64 (int32 words, or bf16 units for 16), mx offset, mn offset (bf16 units))} for the layer / role; cached."""
    key = (id(Ly), role, w if not isinstance(w, tuple) else tuple(w), T)
    if key in _TAB: return _TAB[key]
    nkv, D = Ly.nkv, Ly.D; dev = Ly.ak.device; ws = list(w) if isinstance(w, tuple) else [w] * nkv
    cw, mxo, mno = [], [], []
    for h in range(nkv):
        wh = ws[h]
        if isinstance(w, tuple):
            off = (Ly.ok_ if role == 'K' else Ly.ov_)[h]
            if wh == 16: cw.append(off // 2); mxo.append(0); mno.append(0); continue
            n1 = D * T * wh // 8; n2 = D * (T // G) * 2; cw.append(off // 4); mxo.append(off // 2 + n1 // 2); mno.append(off // 2 + n1 // 2 + n2 // 2)
        else:
            if wh == 16: cw.append(h * D * T); mxo.append(0); mno.append(0); continue
            n1 = nkv * D * T * wh // 8; n2 = nkv * D * (T // G) * 2
            if role == 'K': cw.append(h * D * (T * wh // 32)); mx0 = n1 // 2 + h * D * (T // G)
            else: cw.append(h * T * (D * wh // 32)); mx0 = n1 // 2 + h * T * (D // G)
            mxo.append(mx0); mno.append(mx0 + n2 // 2)
    t = lambda a: torch.tensor(a, dtype=torch.int64, device=dev)
    out = {}
    for wd in sorted(set(ws)): out[wd] = (torch.tensor([h for h in range(nkv) if ws[h] == wd], dtype=torch.int32, device=dev), t(cw), t(mxo), t(mno))
    _TAB[key] = out
    return out


def flush(Ly, role, w, T, rows, d0, n):
    """rows / d0 [B] int64 device tensors; writes ring tokens [d0, d0 + n) of every row into the arena (all widths of the layer / role)."""
    a = Ly.ak if role == 'K' else Ly.av; ring = Ly.wk if role == 'K' else Ly.wv
    nkv, D = Ly.nkv, Ly.D; B = rows.shape[0]; rowa = a.shape[1] // 4
    a32 = a.view(torch.int32); abf = a.view(torch.bfloat16); WR = ring.shape[2]
    for wd, (hl, cw, mxo, mno) in tables(Ly, role, w, T).items():
        nh = hl.shape[0]
        if role == 'K':
            DB = 32
            _kflush[(B, nh, D // DB)](ring, rows, d0, hl, cw, mxo, mno, a32, abf, rowa, n, WR, T, NKV=nkv, D=D, W=wd, DB=DB, NG=n // G, num_warps=4)
        else:
            TB = 8
            _vflush[(B, nh, (n // TB) * (D // G))](ring, rows, d0, hl, cw, mxo, mno, a32, abf, rowa, n, WR, T, NKV=nkv, D=D, W=wd, TB=TB, num_warps=4)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'test':
    os.environ.setdefault('E93_MF', '16'); os.environ.setdefault('E98_KVG', '128')
    import engine98y                       # noqa: F401
    import kvh126 as KH, pack126 as PK
    import packed98 as P, engine98f as EF
    import types
    dev = 'cuda'; torch.manual_seed(1); MF = P.MF; nkv, D, Tc = 4, 256, 2048
    res = {}
    cases = [(2, 2), (3, 3), (4, 4), (8, 8), (16, 16), (2, 4), (3, 2), ((2, 3, 4, 4), (4, 3, 3, 2)), ((2, 16, 3, 8), (16, 4, 2, 3)), ((4, 4, 4, 4), (2, 2, 2, 2))]
    allok = True
    for wk, wv in cases:
        e = types.SimpleNamespace(probe={0: dict(kind='static', bk=wk, bv=wv)}, nkv=nkv, hd=D, dev=dev, capture=None)
        La = KH.ArenaLayerH(e, 0, Tc); Lb = KH.ArenaLayerH(e, 0, Tc)
        for L_ in (La, Lb):
            L_.ak.zero_(); L_.av.zero_()
        ring = (torch.randn(MF, nkv, EF.W, D, device=dev) * torch.rand(MF, nkv, EF.W, 1, device=dev) * 3).to(torch.bfloat16)
        for L_ in (La, Lb): L_.wk.copy_(ring); L_.wv.copy_(ring.flip(-1))
        rows = torch.tensor([1, 3, 4, 7, 9], dtype=torch.long, device=dev); d0 = torch.tensor([0, 128, 256, 128, 640], dtype=torch.long, device=dev)
        for n in (128, 256):
            pos = (d0[:, None] + torch.arange(n, device=dev)[None, :]) % EF.W
            Xk = La.wk[rows[:, None], :, pos].permute(0, 2, 1, 3); Xv = La.wv[rows[:, None], :, pos].permute(0, 2, 1, 3)
            for role, w, X, a in (('K', wk, Xk, La.ak), ('V', wv, Xv, La.av)):
                if isinstance(w, tuple): PK._put_heads(a, La.ok_ if role == 'K' else La.ov_, role, w, Tc, X, rows, d0, D)
                else: PK._put_batch(a, 0, role, w, Tc, X, rows, d0, nkv, D)
            flush(Lb, 'K', wk, Tc, rows, d0, n); flush(Lb, 'V', wv, Tc, rows, d0, n)
        torch.cuda.synchronize()
        ok = bool(torch.equal(La.ak, Lb.ak)) and bool(torch.equal(La.av, Lb.av))
        nd = int((La.ak != Lb.ak).sum()) + int((La.av != Lb.av).sum())
        res[str((wk, wv))] = (ok, nd); allok &= ok
        print(f'wk {wk} wv {wv}: bytes equal {ok} (differ {nd})', flush=True)
        if not ok and not isinstance(wk, tuple) and os.environ.get('FL_DBG'):
            for role, w_, a_, b_ in (('K', wk, La.ak, Lb.ak), ('V', wv, La.av, Lb.av)):
                ca, xa, na = PK._dst(a_, 0, w_, Tc, role, nkv, D); cb, xb, nb = PK._dst(b_, 0, w_, Tc, role, nkv, D)
                print(' ', role, 'codes', int((ca != cb).sum()), 'mx', int((xa != xb).sum()), 'mn', int((na != nb).sum()))
                if role == 'K':
                    bad = (ca != cb).nonzero()[:3]
                    for q_ in bad: print('   idx', q_.tolist(), hex(int(ca[tuple(q_)]) & 0xffffffff), hex(int(cb[tuple(q_)]) & 0xffffffff))
    print('FL126 TEST all_equal', allok, flush=True)
