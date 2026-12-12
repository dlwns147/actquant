"""E-0098 exec_14: engine98j = engine98i with the KV codec at a configurable group size (env E98_KVG, default 32 = engine98i unchanged;
128 for the new runners, user D-084). Import FIRST (before engine98i / hyb93b); it imports engine98i and then, when E98_KVG != 32,
switches every place where G = 32 was fixed, in THIS process only (no existing file is edited):
  codec      K per channel in groups of G tokens, V per token in groups of G channels (head_dim 256 -> 2 groups at G 128), Hadamard
             rotation kept, bf16 max / min per group, codes as before (E-0080 quant_pack arithmetic; 3-bit bit planes of 32 codes are a
             storage layout, unchanged). quant_pack / unpack = packed80.py's own source exec'd with G (hyb93hp.p80 does the same at 32);
             engine93hq.quant_pack3 / unpack3 read engine93hq.G.
  oracle     e61 fq_masked / fq_asym at group G (score98._fqK / _fqV), used by the stage-change requantisation and by the
             fake engine (gen98.FakeEngine.quantize_row) -> the fake-g128 reference.
  residual   KIVI rule at G: the last tokens stay bf16 in the ring until their G-token group is complete; packed target
             t(n) = ((n - G) // G) * G (e61.KV_G = KV_R = G, read by hyb93b.Engine._target at call time); the prompt is packed
             the same way at join (t(L)). Ring width W = 2 G (hyb93hp / packed98 / engine98f / engine93hq W): the ring holds
             positions [t, n] with n - t <= 2 G - 1.
  arena      packed98.part_bytes / ArenaLayer.view use packed98.G -> scales per G values (smaller arenas), seq_bytes -> B formula.
  attention  split kernel with the scale index t // G (K) and d // G (V); the 2 G-wide ring is read by its own kernel, 2 G / 128
             parallel parts per (row, kv head) (positions done .. n, tiles of 32), and a merge kernel combines the partials (exec_14 v2: a combine that looped
             the 256-slot ring serially cost ~15 ms per step at 128 rows). engine98i.attend_arena_i is replaced (EngineI.attend
             looks it up at call time).
Everything else (W4 cache, tiers, fused GDN, FastStore state codecs, sampler) is engine98i's. KVG is recorded in eng.e98i['kvg']."""
import os
import engine98i as EI
import engine98f as EF
import torch
import triton
import triton.language as tl

KVG = int(os.environ.get('E98_KVG', '32'))
assert KVG in (32, 64, 128), KVG
INFO = dict(kvg=KVG, W=2 * KVG)


def _apply(g):
    import e61, hyb93hp as HP, packed98 as P, engine93hq as Q, score98 as S8
    w = 2 * g
    e61.KV_G = e61.KV_R = g
    for m in (HP, P, EF, Q): m.G = g; m.W = w
    src = open('/SSD/actquant_rloop/work/rloop/experiments/E-0080/code/packed80.py').read()
    a, b = src.index('def ext():'), src.index('class PackedLinear'); c, d = src.index('def _sh('), src.index('class Page:')
    ns = dict(torch=torch, os=os, G=g, _EXT=None, __name__='p80', __file__='/SSD/actquant_rloop/work/rloop/experiments/E-0080/code/packed80.py')
    exec(compile(src[a:b] + src[c:d], 'packed80.py[pack]', 'exec'), ns)
    HP._P80 = ns
    from e61 import fq_masked, fq_asym
    S8._fqK = lambda x, bw: x if bw is None or bw >= 16 else fq_masked(x[None], bw, g, -2, None)[0]
    S8._fqV = lambda x, bw: x if bw is None or bw >= 16 else fq_asym(x[None], bw, g, -1)[0]
    S8.tg = lambda p: ((p - g) // g) * g if p > g else 0
    S8.t_pack = lambda j, L: L if j < S8.tg(L) else g * (j // g) + 2 * g


# ================================================================================================ attention kernels at group G
@triton.jit
def _ktg(AK32, AKbf, rb32, rbbf, h, T, w, t, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, i2, i3, i4, i8):
    """engine98f._kt with the scale index per GQ tokens."""
    if w == 16:
        k = tl.load(AKbf + rbbf + h * D * T + d[:, None] * T + t[None, :]).to(tl.float32)
    else:
        n1 = NKV * D * T * w // 8
        n2 = NKV * D * (T // GQ) * 2
        TW = T * w // 32
        cb = AK32 + rb32 + h * D * TW + d[:, None] * TW
        if w == 3:
            g = t // 32; i = t % 32
            wlo = tl.load(cb + (3 * g + i // 16)[None, :]); whi = tl.load(cb + (3 * g + 2)[None, :])
            c = ((wlo >> (2 * (i % 16))[None, :]) & 3) | (((whi >> i[None, :]) & 1) << 2)
        else:
            per = 32 // w
            wd = tl.load(cb + (t // per)[None, :])
            c = (wd >> ((t % per) * w)[None, :]) & ((1 << w) - 1)
        sidx = rbbf + n1 // 2 + h * D * (T // GQ) + d[:, None] * (T // GQ) + (t // GQ)[None, :]
        mx = tl.load(AKbf + sidx).to(tl.float32); mn = tl.load(AKbf + sidx + n2 // 2).to(tl.float32)
        inv = tl.where(w == 2, i2, tl.where(w == 3, i3, tl.where(w == 4, i4, i8)))
        s = tl.maximum((mx - mn) * inv, 1e-10)
        k = (c.to(tl.float32) * s + mn).to(tl.bfloat16).to(tl.float32)
    return k


@triton.jit
def _vtg(AV32, AVbf, rb32, rbbf, h, T, w, t, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, i2, i3, i4, i8):
    """engine98f._vt with the scale index per GQ channels."""
    if w == 16:
        v = tl.load(AVbf + rbbf + h * T * D + t[:, None] * D + d[None, :]).to(tl.float32)
    else:
        n1 = NKV * D * T * w // 8
        n2 = NKV * D * (T // GQ) * 2
        DW = D * w // 32
        cb = AV32 + rb32 + h * T * DW + t[:, None] * DW
        if w == 3:
            g = d // 32; i = d % 32
            wlo = tl.load(cb + (3 * g + i // 16)[None, :]); whi = tl.load(cb + (3 * g + 2)[None, :])
            c = ((wlo >> (2 * (i % 16))[None, :]) & 3) | (((whi >> i[None, :]) & 1) << 2)
        else:
            per = 32 // w
            wd = tl.load(cb + (d // per)[None, :])
            c = (wd >> ((d % per) * w)[None, :]) & ((1 << w) - 1)
        sidx = rbbf + n1 // 2 + h * T * (D // GQ) + t[:, None] * (D // GQ) + (d // GQ)[None, :]
        mx = tl.load(AVbf + sidx).to(tl.float32); mn = tl.load(AVbf + sidx + n2 // 2).to(tl.float32)
        inv = tl.where(w == 2, i2, tl.where(w == 3, i3, tl.where(w == 4, i4, i8)))
        s = tl.maximum((mx - mn) * inv, 1e-10)
        v = (c.to(tl.float32) * s + mn).to(tl.bfloat16).to(tl.float32)
    return v


@triton.jit
def _attn_split_j(Qp, AK32, AKbf, AV32, AVbf, META, DONE, MO, LO, OO, rowk, rowv, scale, i2, i3, i4, i8, NST,
                  NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, SPL: tl.constexpr, GQ: tl.constexpr):
    """engine98i._attn_split_i (arena split of SPL positions, skipped at or past the row's packed count) with group GQ; partial
    index sp of NST (= arena splits + ring parts) per (row, kv head)."""
    pid = tl.program_id(0); sp = tl.program_id(1)
    r = pid // NKV; h = pid % NKV
    done = tl.load(DONE + r).to(tl.int32)
    if sp * SPL < done:
        wk = tl.load(META + r * 3); wv = tl.load(META + r * 3 + 1); T = tl.load(META + r * 3 + 2)
        t_end = tl.minimum(done, sp * SPL + SPL)
        rr = tl.arange(0, RP); d = tl.arange(0, D)
        q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
        m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
        r64 = r.to(tl.int64)
        rk32 = r64 * rowk; rkbf = r64 * rowk * 2; rv32 = r64 * rowv; rvbf = r64 * rowv * 2
        for t0 in range(sp * SPL, t_end, BT):
            t = t0 + tl.arange(0, BT)
            k = _ktg(AK32, AKbf, rk32, rkbf, h, T, wk, t, d, NKV, D, GQ, i2, i3, i4, i8)
            s = tl.dot(q, k, input_precision='ieee') * scale
            mnew = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
            v = _vtg(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, GQ, i2, i3, i4, i8)
            l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, v, input_precision='ieee'); m = mnew
        o = (pid.to(tl.int64) * NST + sp) * RP + rr
        tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)


@triton.jit
def _attn_ring_j(Qp, WK, WV, DONE, LENS, MO, LO, OO, scale, NSPA, NST,
                 NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, WR: tl.constexpr, PART: tl.constexpr):
    """BF16 ring (positions done .. n, slot = position mod WR), part k = positions [done + k PART, done + (k + 1) PART) -> partial
    index NSPA + k. done is a multiple of PART's group, so a BT tile never wraps. An empty part stores m = -inf, l = 0, acc = 0
    (weight exp(-inf - M) = 0 in the merge; part 0 always holds position done <= n, so M is finite)."""
    pid = tl.program_id(0); k = tl.program_id(1); r = pid // NKV
    done = tl.load(DONE + r).to(tl.int32); n = tl.load(LENS + r).to(tl.int32)
    rr = tl.arange(0, RP); d = tl.arange(0, D)
    m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
    a0 = done + k * PART; a1 = tl.minimum(n + 1, a0 + PART)
    if a0 < a1:
        q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
        base = pid.to(tl.int64) * WR
        for t0 in range(a0, a1, BT):                     # the first tile holds position a0 <= n: m is finite after it
            t = t0 + tl.arange(0, BT); j = t % WR
            wk = tl.load(WK + (base + j)[:, None] * D + d[None, :]).to(tl.float32)
            s = tl.dot(q, tl.trans(wk), input_precision='ieee') * scale
            s = tl.where((t < a1)[None, :], s, float('-inf'))
            mnew = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
            wv = tl.load(WV + (base + j)[:, None] * D + d[None, :]).to(tl.float32)
            l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, wv, input_precision='ieee'); m = mnew
    o = (pid.to(tl.int64) * NST + NSPA + k) * RP + rr
    tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)


@triton.jit
def _attn_merge_j(MO, LO, OO, DONE, OUT, NSPA, NST, NRP: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr,
                  SPL: tl.constexpr):
    """merge the ring parts (indices NSPA ..) and the arena splits 0 .. ceil(done / SPL) - 1, fixed order."""
    pid = tl.program_id(0); r = pid // NKV
    done = tl.load(DONE + r).to(tl.int32)
    rr = tl.arange(0, RP); d = tl.arange(0, D)
    nsp = (done + SPL - 1) // SPL
    b = pid.to(tl.int64) * NST
    M = tl.load(MO + (b + NSPA) * RP + rr)                 # ring part 0 is never empty
    for x in range(1, NRP): M = tl.maximum(M, tl.load(MO + (b + NSPA + x) * RP + rr))
    for sp in range(0, nsp): M = tl.maximum(M, tl.load(MO + (b + sp) * RP + rr))
    L = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
    for x in range(0, NRP):
        o = (b + NSPA + x) * RP + rr; a = tl.exp(tl.load(MO + o) - M)
        L = L + a * tl.load(LO + o); acc = acc + a[:, None] * tl.load(OO + o[:, None] * D + d[None, :])
    for sp in range(0, nsp):
        o = (b + sp) * RP + rr; a = tl.exp(tl.load(MO + o) - M)
        L = L + a * tl.load(LO + o); acc = acc + a[:, None] * tl.load(OO + o[:, None] * D + d[None, :])
    out = acc / L[:, None]
    tl.store(OUT + (pid * R + rr)[:, None] * D + d[None, :], out, mask=rr[:, None] < R)


RING_PART = int(os.environ.get('E98J_RPART', '128'))


def attend_arena_j(qr, Ly, meta, done, lens, scaling, nsp):
    MF_, Hh, D = qr.shape; nkv = Ly.nkv; R = Hh // nkv; RP = 16; WR = Ly.wk.shape[2]
    assert WR == 2 * KVG and WR % RING_PART == 0 and RING_PART % 32 == 0 and KVG % 32 == 0
    qf = qr.contiguous(); nrp = WR // RING_PART; nst = nsp + nrp
    MO = torch.empty(MF_ * nkv * nst * RP, device=qr.device, dtype=torch.float32); LO = torch.empty_like(MO)
    OO = torch.empty(MF_ * nkv * nst * RP, D, device=qr.device, dtype=torch.float32)
    ak, av = Ly.ak, Ly.av
    _attn_split_j[(MF_ * nkv, nsp)](qf, ak.view(torch.int32), ak.view(torch.bfloat16), av.view(torch.int32), av.view(torch.bfloat16), meta, done,
                                    MO, LO, OO, ak.shape[1] // 4, av.shape[1] // 4, float(scaling), EF._INV[2], EF._INV[3], EF._INV[4], EF._INV[8], nst,
                                    NKV=nkv, D=D, R=R, RP=RP, BT=32, SPL=EF.SPLIT, GQ=KVG, num_warps=4, enable_fp_fusion=False)
    _attn_ring_j[(MF_ * nkv, nrp)](qf, Ly.wk, Ly.wv, done, lens, MO, LO, OO, float(scaling), nsp, nst,
                                   NKV=nkv, D=D, R=R, RP=RP, BT=32, WR=WR, PART=RING_PART, num_warps=4, num_stages=1, enable_fp_fusion=False)
    out = torch.empty(MF_, Hh, D, device=qr.device, dtype=torch.float32)
    _attn_merge_j[(MF_ * nkv,)](MO, LO, OO, done, out, nsp, nst, NRP=nrp, NKV=nkv, D=D, R=R, RP=RP, SPL=EF.SPLIT, num_warps=4, enable_fp_fusion=False)
    return out


if KVG != 32:
    _apply(KVG)
    EI.attend_arena_i = attend_arena_j
    _build_i = EI.build

    def build(*a, **kw):
        eng, ctx = _build_i(*a, **kw)
        eng.e98i = dict(eng.e98i, kvg=KVG, ring=2 * KVG)
        return eng, ctx
    EI.build = build
else:
    build = EI.build
