"""E-0098 exec_16: engine98t = engine98j (KV g128, ring 2G) tuned for throughput (D-087). Import FIRST (before engine98i / hyb93b), after
setting E93_MF (512 for the throughput runs). Storage, codecs, KIVI rule, stage rules, W4 cache, fused GDN, FastStore state codecs are
engine98j's (state arms: set E98T_K=1 to import engine98k first = exec_15's fused state step; recorded in INFO['k']).
What changes (each behind env E98T_*; E98T=0 -> engine98j unchanged):
 1. ATT (E98T_ATT=tc, default): the packed-arena split kernel and the ring kernel run their two dots on tensor cores
    (input_precision 'tf32' instead of 'ieee'; the dequantised K / V are bf16 values, exact in tf32; q and p are rounded to tf32),
    and the K scale / zero (one group of G = 128 tokens per channel) is loaded once per 32-token tile as a [D] vector instead of a
    [D, 32] gather (same values). Merge kernel unchanged (fp32).
 2. Host (E98T_HOST=1): the sampler's per-row Python scalar reads become one .tolist(); step() builds the done / token vectors with
    one tensor op instead of an MF-long Python loop. Same values.
 3. Scale-out: MF up to 512 (one slice, row tiers 512 / 256 / 128 / ... / 8), Tmax sized to the run's cap (run98t / sched98t), so
    a 4B W4 model + packed g128 KV fits 512 rows at cap 16K on a 96 GB GPU (B formula of packed98j, margin env E98T_MARGIN GiB).
Numerics differ from engine98j (D-081): accept by (a) codec oracle (storage is unchanged: identical code path), (b) teacher-forced
top-1 vs engine98j, (c) 100-item cap-8K MATH smoke."""
import os
if os.environ.get('E98T_K') == '1':
    import engine98k                                    # noqa: F401  exec_15 (fused state codec in the GDN step), imports engine98j
import engine98j as EJ
import engine98i as EI
import engine98f as EF
import torch
import triton
import triton.language as tl

ON = os.environ.get('E98T', '1') == '1'
CFG = dict(ATT=os.environ.get('E98T_ATT', 'tc') if ON else 'j', HOST=ON and os.environ.get('E98T_HOST', '1') == '1', MF=EF.MF, kvg=EJ.KVG,
           k=os.environ.get('E98T_K') == '1')
INFO = CFG
PREC = 'tf32' if CFG['ATT'] == 'tc' else 'ieee'
NW = int(os.environ.get('E98T_NW', '8')); BT = int(os.environ.get('E98T_BT', '64')); VEC = os.environ.get('E98T_VEC', '1') == '1'
CFG.update(NW=NW, BT=BT, VEC=VEC)


@triton.jit
def _ktt(AK32, AKbf, rb32, rbbf, h, T, w, t0, t, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, i2, i3, i4, i8):
    """engine98j._ktg with the per-channel scale of group t0 // GQ loaded once ([D]); a BT tile never crosses a GQ group (BT | GQ)."""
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
        sidx = rbbf + n1 // 2 + h * D * (T // GQ) + d * (T // GQ) + t0 // GQ
        mx = tl.load(AKbf + sidx).to(tl.float32); mn = tl.load(AKbf + sidx + n2 // 2).to(tl.float32)
        inv = tl.where(w == 2, i2, tl.where(w == 3, i3, tl.where(w == 4, i4, i8)))
        s = tl.maximum((mx - mn) * inv, 1e-10)
        k = (c.to(tl.float32) * s[:, None] + mn[:, None]).to(tl.bfloat16).to(tl.float32)
    return k


@triton.jit
def _ktv(AK32, AKbf, rb32, rbbf, h, T, w, t0, t, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, i2, i3, i4, i8):
    """_ktt with the codes of widths 2 / 4 / 8 unpacked from [D, BT / per] word loads (one load per 32-bit word instead of one per
    code); 3 / 16 -> _ktt. Same codes, same scale arithmetic -> the same dequantised values."""
    if w == 2:
        k = _kunp(AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV, D, GQ, BT, 2, i2)
    elif w == 4:
        k = _kunp(AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV, D, GQ, BT, 4, i4)
    elif w == 8:
        k = _kunp(AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV, D, GQ, BT, 8, i8)
    else:
        k = _ktt(AK32, AKbf, rb32, rbbf, h, T, w, t0, t, d, NKV, D, GQ, i2, i3, i4, i8)
    return k


@triton.jit
def _kunp(AK32, AKbf, rb32, rbbf, h, T, t0, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, W: tl.constexpr, inv):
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
    return (c.to(tl.float32) * s[:, None] + mn[:, None]).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _vunp(AV32, AVbf, rb32, rbbf, h, T, t, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, W: tl.constexpr, inv):
    PER: tl.constexpr = 32 // W; DW: tl.constexpr = D * W // 32; NG: tl.constexpr = D // GQ
    n1 = NKV * D * T * W // 8
    n2 = NKV * D * (T // GQ) * 2
    jw = tl.arange(0, DW); sh = tl.arange(0, PER) * W
    wd = tl.load(AV32 + rb32 + h * T * DW + t[:, None] * DW + jw[None, :])
    c = tl.reshape((wd[:, :, None] >> sh[None, None, :]) & ((1 << W) - 1), [BT, D])
    g = tl.arange(0, NG)
    sidx = rbbf + n1 // 2 + h * T * NG + t[:, None] * NG + g[None, :]
    mx = tl.load(AVbf + sidx).to(tl.float32); mn = tl.load(AVbf + sidx + n2 // 2).to(tl.float32)
    s = tl.maximum((mx - mn) * inv, 1e-10)
    sb = tl.reshape(tl.broadcast_to(s[:, :, None], [BT, NG, GQ]), [BT, D]); mb = tl.reshape(tl.broadcast_to(mn[:, :, None], [BT, NG, GQ]), [BT, D])
    return (c.to(tl.float32) * sb + mb).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _vtv(AV32, AVbf, rb32, rbbf, h, T, w, t, d, NKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr, BT: tl.constexpr, i2, i3, i4, i8):
    if w == 2:
        v = _vunp(AV32, AVbf, rb32, rbbf, h, T, t, NKV, D, GQ, BT, 2, i2)
    elif w == 4:
        v = _vunp(AV32, AVbf, rb32, rbbf, h, T, t, NKV, D, GQ, BT, 4, i4)
    elif w == 8:
        v = _vunp(AV32, AVbf, rb32, rbbf, h, T, t, NKV, D, GQ, BT, 8, i8)
    else:
        v = EJ._vtg(AV32, AVbf, rb32, rbbf, h, T, w, t, d, NKV, D, GQ, i2, i3, i4, i8)
    return v


@triton.jit
def _attn_split_t(Qp, AK32, AKbf, AV32, AVbf, META, DONE, MO, LO, OO, rowk, rowv, scale, i2, i3, i4, i8, NST,
                  NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, SPL: tl.constexpr, GQ: tl.constexpr,
                  PREC: tl.constexpr, VEC: tl.constexpr):
    """engine98j._attn_split_j with _ktt (VEC: _ktv / _vtv word-vector unpack) and dots at PREC."""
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
            if VEC:
                k = _ktv(AK32, AKbf, rk32, rkbf, h, T, wk, t0, t, d, NKV, D, GQ, BT, i2, i3, i4, i8)
            else:
                k = _ktt(AK32, AKbf, rk32, rkbf, h, T, wk, t0, t, d, NKV, D, GQ, i2, i3, i4, i8)
            s = tl.dot(q, k, input_precision=PREC) * scale
            mnew = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
            if VEC:
                v = _vtv(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, GQ, BT, i2, i3, i4, i8)
            else:
                v = EJ._vtg(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, GQ, i2, i3, i4, i8)
            l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, v, input_precision=PREC); m = mnew
        o = (pid.to(tl.int64) * NST + sp) * RP + rr
        tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)


@triton.jit
def _attn_ring_t(Qp, WK, WV, DONE, LENS, MO, LO, OO, scale, NSPA, NST,
                 NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, WR: tl.constexpr, PART: tl.constexpr,
                 PREC: tl.constexpr):
    """engine98j._attn_ring_j with dots at PREC."""
    pid = tl.program_id(0); k = tl.program_id(1); r = pid // NKV
    done = tl.load(DONE + r).to(tl.int32); n = tl.load(LENS + r).to(tl.int32)
    rr = tl.arange(0, RP); d = tl.arange(0, D)
    m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
    a0 = done + k * PART; a1 = tl.minimum(n + 1, a0 + PART)
    if a0 < a1:
        q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
        base = pid.to(tl.int64) * WR
        for t0 in range(a0, a1, BT):
            t = t0 + tl.arange(0, BT); j = t % WR
            wk = tl.load(WK + (base + j)[:, None] * D + d[None, :]).to(tl.float32)
            s = tl.dot(q, tl.trans(wk), input_precision=PREC) * scale
            s = tl.where((t < a1)[None, :], s, float('-inf'))
            mnew = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
            wv = tl.load(WV + (base + j)[:, None] * D + d[None, :]).to(tl.float32)
            l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, wv, input_precision=PREC); m = mnew
    o = (pid.to(tl.int64) * NST + NSPA + k) * RP + rr
    tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)


def attend_arena_t(qr, Ly, meta, done, lens, scaling, nsp):
    MF_, Hh, D = qr.shape; nkv = Ly.nkv; R = Hh // nkv; RP = 16; WR = Ly.wk.shape[2]; G = EJ.KVG; PART = EJ.RING_PART
    assert WR == 2 * G and WR % PART == 0 and G % 32 == 0
    qf = qr.contiguous(); nrp = WR // PART; nst = nsp + nrp
    MO = torch.empty(MF_ * nkv * nst * RP, device=qr.device, dtype=torch.float32); LO = torch.empty_like(MO)
    OO = torch.empty(MF_ * nkv * nst * RP, D, device=qr.device, dtype=torch.float32)
    ak, av = Ly.ak, Ly.av
    _attn_split_t[(MF_ * nkv, nsp)](qf, ak.view(torch.int32), ak.view(torch.bfloat16), av.view(torch.int32), av.view(torch.bfloat16), meta, done,
                                    MO, LO, OO, ak.shape[1] // 4, av.shape[1] // 4, float(scaling), EF._INV[2], EF._INV[3], EF._INV[4], EF._INV[8], nst,
                                    NKV=nkv, D=D, R=R, RP=RP, BT=BT, SPL=EF.SPLIT, GQ=G, PREC=PREC, VEC=VEC, num_warps=NW, enable_fp_fusion=False)
    _attn_ring_t[(MF_ * nkv, nrp)](qf, Ly.wk, Ly.wv, done, lens, MO, LO, OO, float(scaling), nsp, nst,
                                   NKV=nkv, D=D, R=R, RP=RP, BT=32, WR=WR, PART=PART, PREC=PREC, num_warps=4, num_stages=1, enable_fp_fusion=False)
    out = torch.empty(MF_, Hh, D, device=qr.device, dtype=torch.float32)
    EJ._attn_merge_j[(MF_ * nkv,)](MO, LO, OO, done, out, nsp, nst, NRP=nrp, NKV=nkv, D=D, R=R, RP=RP, SPL=EF.SPLIT, num_warps=4, enable_fp_fusion=False)
    return out


# ================================================================================================ host: sampler / step without per-row scalar reads
class Sampler(EI.Sampler):
    """engine98i.Sampler; the recorded signals are read with one .tolist() (same float64 values)."""
    def __call__(s, lg, rows):
        if not (s.ok and CFG['HOST'] and s.mode == 'prod'): return super().__call__(lg, rows)
        n = lg.shape[0]; S_ = lg.float().reshape(n, -1)
        u = torch.zeros(n, dtype=torch.float64)
        for r, x in enumerate(rows):
            if x is not None: u[r] = torch.rand(1, generator=x[0]['gen'], dtype=torch.float64)[0]
        tv, ti = torch.topk(S_, s.K, -1)
        p = torch.softmax(tv, -1)
        asc = p.flip(-1); cum = asc.cumsum(-1); rem = cum <= (1 - s.TP); rem[:, -1] = False
        keep = (~rem).flip(-1)
        pk = torch.where(keep, tv, float('-inf')); pr = torch.softmax(pk, -1)
        order = torch.argsort(ti, -1); ids = ti.gather(1, order); pv = pr.gather(1, order)
        cs = pv.double().cumsum(-1); v = (u.to(cs.device) * cs[:, -1]).unsqueeze(1)
        jj = torch.searchsorted(cs, v, right=True).squeeze(1).clamp_max(s.K - 1)
        j = ids.gather(1, jj[:, None])[:, 0]
        lp = torch.log_softmax(S_, -1); ent = -(lp.exp() * lp).sum(-1)
        lpj = torch.log(pv.gather(1, jj[:, None])[:, 0].clamp_min(1e-30))
        res = torch.stack([ent.double(), (tv[:, 0] - tv[:, 1]).double(), lpj.double(), j.double()], 1).cpu().tolist()
        out = []
        for r, x in enumerate(rows):
            if x is None: out.append(None); continue
            it = x[0]; a = res[r]; it['ent'].append(a[0]); it['marg'].append(a[1]); it['lp'].append(a[2]); out.append(int(a[3]))
        return out


def _step_t(s, sl, toks, m=None):
    """engine98i.EngineI.step with the MF-long Python loops (done vector, lens += 1) as tensor ops; same values."""
    m = m or EF.MF; v = sl.view(m); MF = EF.MF
    if s.state_store: s.state_store.begin_step(v)
    tf = torch.full((MF,), s.pad_id, dtype=torch.long); tf[:m] = toks
    live = torch.tensor([it is not None for it in sl.items], dtype=torch.bool)
    dn = torch.zeros(MF, dtype=torch.long)
    if sl.done:
        ks = [r for r in sl.done if sl.items[r] is not None]
        if ks: dn[ks] = torch.tensor([sl.done[r] for r in ks], dtype=torch.long)
    sl.lens_dev.copy_(sl.lens, non_blocking=False); sl.toks_dev.copy_(tf); sl.done_dev.copy_(dn)
    sl.meta_d.copy_(sl.meta_h)
    for i in s.att: v.cache.layers[i].lens = v.lens_dev
    s._cur_lens, s._cur_done, s._cur_slice = v.lens_dev, v.done_dev, v; EI.H._State.active = s; s.nch = 1
    try:
        if s.use_graph and s.graph_info['failed'] is None: lg = s._graph_step(v)
        else: lg = s._fwd(v).clone()
    finally:
        EI.H._State.active = None
        if s.state_store: s.state_store.cur = None
    s.stats['forwards'] += 1; s.tstats[m] = s.tstats.get(m, 0) + 1
    if torch.is_tensor(sl.lens): sl.lens += live.to(sl.lens.dtype)
    else:
        for r in range(MF):
            if sl.items[r] is not None: sl.lens[r] += 1
    s._pack_rows(sl)
    return lg


if ON:
    if CFG['ATT'] == 'tc': EI.attend_arena_i = attend_arena_t
    if CFG['HOST']: EI.EngineI.step = torch.no_grad()(_step_t)
    _build_prev = EI.build

    def build(*a, **kw):
        eng, ctx = _build_prev(*a, **kw)
        eng.e98i = dict(eng.e98i, e98t=dict(CFG))
        return eng, ctx
    EI.build = build
else:
    build = EI.build
