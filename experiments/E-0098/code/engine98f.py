"""E-0098 exec_10: engine98f = packed98.EngineArena made fast. Storage, codecs and stage rules are packed98's (unchanged);
what changes is how a decode step is computed.

 1. MF (fixed slot rows per forward) = env E93_MF, default 128 here (packed98: 32). Every op of a decode call still sees one shape
    whatever B is, so a row's result cannot depend on B. Set before hyb93b is imported (this module must be imported first).
 2. Attention over the packed arena: ONE Triton kernel per layer for all MF rows (packed98: a Python loop over rows, and an fp32 copy
    of the 16-bit stage per row). Per-row metadata (K width, V width, stage capacity T) on the device; the kernel reads each row's
    arena in that row's own layout (16 / 8 / 4 / 3 / 2 bit), dequantizes exactly as packed98 stores it (bf16(c * s + mn), s =
    max((mx - mn) * fl32(1 / (2^b - 1)), 1e-10), no FMA contraction), and runs split-K flash decoding: splits of SPLIT = 1024
    ABSOLUTE positions, each split only over its positions < done (the row's packed count). Empty splits are exact no-ops in the
    combine, so the result depends neither on Tmax / Tcap nor on B. A second kernel combines the splits in the fixed order
    0, 1, ... with the BF16 ring (positions [done, lens], as packed98) and returns the output in the rotated basis.
 3. W4 linears: a packed W4 GEMM (Triton, after engine93sw's k93w4._wmm) on decode inputs of exactly MF rows: codes dequantized in
    registers with engine93hq's exact arithmetic (bf16(((c - z) * scale) / sv), IEEE division, no FMA), tl.dot bf16 x bf16 -> fp32,
    split-K partials summed in a fixed order, cast to BF16. Prefill keeps deq + F.linear (as before).
 4. CUDA graph over the decode forward (rows without a state codec). The recurrent / conv state dicts of the slice are made
    in-place (an assignment copies into the existing tensor), so a replay reads and writes the same buffers.
 5. Sampling for all rows at once (one [MF, V] call; row-local ops), one host transfer per step.
 6. Compaction: when the queue is empty, rows of the last non-empty slice move into free slots of earlier slices (a row's data is
    copied bitwise; every op is row-local and slot-independent), so the long tail runs on fewer forwards.
 7. Optional (env E98F_GDN=1; default OFF until its acceptance passes): rows without a state codec run the one-token GDN recurrence as
    a fused Triton kernel (code/gdn98f.py). S2 / S3 always keep HF's function (their codec wraps the state).
 W4 path: env E98F_W4 = 'tri' (default, packed GEMM) or 'deq' (engine93hq's deq + F.linear at MF rows).
"""
import os
os.environ.setdefault('E93_MF', '128')
import copy, time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import hyb93b as H
assert H.MF == int(os.environ['E93_MF']), 'import engine98f before hyb93b'
import hyb93hp as HP
import engine93hq as Q
import packed98 as P
import score98 as S8

MF, W, G = H.MF, HP.W, HP.G
SPLIT = 1024
_INV = {b: float(torch.tensor(1.0, dtype=torch.float32) / (2 ** b - 1)) for b in (2, 3, 4, 8)}
ON = dict(w4=False)


# ================================================================================================ attention kernels
@triton.jit
def _kt(AK32, AKbf, rb32, rbbf, h, T, w, t, d, NKV: tl.constexpr, D: tl.constexpr, i2, i3, i4, i8):
    """K tile [D, BT] fp32 of row base (rb32 int32 elements / rbbf bf16 elements), kv head h, positions t, width w."""
    if w == 16:
        k = tl.load(AKbf + rbbf + h * D * T + d[:, None] * T + t[None, :]).to(tl.float32)
    else:
        n1 = NKV * D * T * w // 8                      # bytes of codes
        n2 = NKV * D * (T // 32) * 2                   # bytes of one scale array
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
        sidx = rbbf + n1 // 2 + h * D * (T // 32) + d[:, None] * (T // 32) + (t // 32)[None, :]
        mx = tl.load(AKbf + sidx).to(tl.float32); mn = tl.load(AKbf + sidx + n2 // 2).to(tl.float32)
        inv = tl.where(w == 2, i2, tl.where(w == 3, i3, tl.where(w == 4, i4, i8)))
        s = tl.maximum((mx - mn) * inv, 1e-10)
        k = (c.to(tl.float32) * s + mn).to(tl.bfloat16).to(tl.float32)
    return k


@triton.jit
def _vt(AV32, AVbf, rb32, rbbf, h, T, w, t, d, NKV: tl.constexpr, D: tl.constexpr, i2, i3, i4, i8):
    """V tile [BT, D] fp32."""
    if w == 16:
        v = tl.load(AVbf + rbbf + h * T * D + t[:, None] * D + d[None, :]).to(tl.float32)
    else:
        n1 = NKV * D * T * w // 8
        n2 = NKV * D * (T // 32) * 2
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
        sidx = rbbf + n1 // 2 + h * T * (D // 32) + t[:, None] * (D // 32) + (d // 32)[None, :]
        mx = tl.load(AVbf + sidx).to(tl.float32); mn = tl.load(AVbf + sidx + n2 // 2).to(tl.float32)
        inv = tl.where(w == 2, i2, tl.where(w == 3, i3, tl.where(w == 4, i4, i8)))
        s = tl.maximum((mx - mn) * inv, 1e-10)
        v = (c.to(tl.float32) * s + mn).to(tl.bfloat16).to(tl.float32)
    return v


@triton.jit
def _attn_split(Qp, AK32, AKbf, AV32, AVbf, META, DONE, MO, LO, OO, rowk, rowv, scale, i2, i3, i4, i8, NSP,
                NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, SPL: tl.constexpr):
    pid = tl.program_id(0); sp = tl.program_id(1)
    r = pid // NKV; h = pid % NKV
    done = tl.load(DONE + r).to(tl.int32)
    wk = tl.load(META + r * 3); wv = tl.load(META + r * 3 + 1); T = tl.load(META + r * 3 + 2)
    t_end = tl.minimum(done, sp * SPL + SPL)
    rr = tl.arange(0, RP); d = tl.arange(0, D)
    q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
    m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
    r64 = r.to(tl.int64)
    rk32 = r64 * rowk; rkbf = r64 * rowk * 2; rv32 = r64 * rowv; rvbf = r64 * rowv * 2
    for t0 in range(sp * SPL, t_end, BT):
        t = t0 + tl.arange(0, BT)
        k = _kt(AK32, AKbf, rk32, rkbf, h, T, wk, t, d, NKV, D, i2, i3, i4, i8)
        s = tl.dot(q, k, input_precision='ieee') * scale
        mnew = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
        v = _vt(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, i2, i3, i4, i8)
        l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, v, input_precision='ieee'); m = mnew
    o = (pid.to(tl.int64) * NSP + sp) * RP + rr
    tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)


@triton.jit
def _attn_combine(Qp, MO, LO, OO, WK, WV, DONE, LENS, OUT, scale, NSP,
                  NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, WR: tl.constexpr, SPL: tl.constexpr):
    pid = tl.program_id(0); r = pid // NKV
    done = tl.load(DONE + r).to(tl.int32); n = tl.load(LENS + r).to(tl.int32)
    rr = tl.arange(0, RP); d = tl.arange(0, D); j = tl.arange(0, WR)
    q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
    wk = tl.load(WK + (pid.to(tl.int64) * WR + j)[:, None] * D + d[None, :]).to(tl.float32)            # [WR, D]
    ws = tl.dot(q, tl.trans(wk), input_precision='ieee') * scale                                       # [RP, WR]
    valid = (((j - done) % WR + WR) % WR) <= (n - done)
    ws = tl.where(valid[None, :], ws, float('-inf'))
    M = tl.max(ws, 1)
    nsp = (done + SPL - 1) // SPL
    for sp in range(0, nsp):
        o = (pid.to(tl.int64) * NSP + sp) * RP + rr
        M = tl.maximum(M, tl.load(MO + o))
    pw = tl.exp(ws - M[:, None])
    wv = tl.load(WV + (pid.to(tl.int64) * WR + j)[:, None] * D + d[None, :]).to(tl.float32)
    L = tl.sum(pw, 1); acc = tl.dot(pw, wv, input_precision='ieee')
    for sp in range(0, nsp):
        o = (pid.to(tl.int64) * NSP + sp) * RP + rr
        a = tl.exp(tl.load(MO + o) - M)
        L = L + a * tl.load(LO + o); acc = acc + a[:, None] * tl.load(OO + o[:, None] * D + d[None, :])
    out = acc / L[:, None]
    tl.store(OUT + (pid * R + rr)[:, None] * D + d[None, :], out, mask=rr[:, None] < R)


def attend_arena(qr, Ly, meta, done, lens, scaling, nsp):
    """qr [MF, Hh, D] fp32 rotated queries -> [MF, Hh, D] fp32 (rotated basis)."""
    MF_, Hh, D = qr.shape; nkv = Ly.nkv; R = Hh // nkv; RP = 16
    qf = qr.contiguous()
    MO = torch.empty(MF_ * nkv * nsp * RP, device=qr.device, dtype=torch.float32); LO = torch.empty_like(MO)
    OO = torch.empty(MF_ * nkv * nsp * RP, D, device=qr.device, dtype=torch.float32)
    ak, av = Ly.ak, Ly.av
    _attn_split[(MF_ * nkv, nsp)](qf, ak.view(torch.int32), ak.view(torch.bfloat16), av.view(torch.int32), av.view(torch.bfloat16), meta, done,
                                  MO, LO, OO, ak.shape[1] // 4, av.shape[1] // 4, float(scaling), _INV[2], _INV[3], _INV[4], _INV[8], nsp,
                                  NKV=nkv, D=D, R=R, RP=RP, BT=32, SPL=SPLIT, num_warps=4, enable_fp_fusion=False)
    out = torch.empty(MF_, Hh, D, device=qr.device, dtype=torch.float32)
    _attn_combine[(MF_ * nkv,)](qf, MO, LO, OO, Ly.wk, Ly.wv, done, lens, out, float(scaling), nsp,
                                NKV=nkv, D=D, R=R, RP=RP, WR=W, SPL=SPLIT, num_warps=4, enable_fp_fusion=False)
    return out


# ================================================================================================ W4 GEMM
@triton.jit
def _w4mm(X, CT, SCT, ZT, SV, PO, N, K, KS, M: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """program (n block, k split): all M rows. Codes / scales / zeros transposed ([K/8, N], [K/128, N]): loads coalesced along N."""
    pn = tl.program_id(0); ps = tl.program_id(1)
    rm = tl.arange(0, M); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((M, BN), dtype=tl.float32)
    for kb in range(0, KS, BK):
        k0 = ps * KS + kb; kk = k0 + rk
        x = tl.load(X + rm[:, None] * K + kk[None, :])
        wd = tl.load(CT + (kk // 8)[:, None].to(tl.int64) * N + rn[None, :])
        c = (wd >> ((kk % 8) * 4)[:, None]) & 15
        g = k0 // 128
        sc = tl.load(SCT + g * N + rn); z = tl.load(ZT + g * N + rn).to(tl.float32); sv = tl.load(SV + kk)
        q = (c.to(tl.float32) - z[None, :]) * sc[None, :]
        wq = tl.div_rn(q, sv[:, None]).to(tl.bfloat16)                 # engine93hq's dequant, bitwise
        acc = tl.dot(x, wq, acc)
    tl.store(PO + (ps * M + rm[:, None]).to(tl.int64) * N + rn[None, :], acc)


def w4cfg(N, K):
    S = 4 if (K // 128) % 4 == 0 else (2 if (K // 128) % 2 == 0 else 1)
    return 64, 128, S


def _tr(lin):
    """transposed copies of the packed weight (same bits), made once per linear."""
    if not hasattr(lin, '_ct'):
        lin._ct = lin.codes.t().contiguous(); lin._sct = lin.scale.t().contiguous(); lin._zt = lin.zero.t().contiguous()
    return lin._ct, lin._sct, lin._zt


def w4mm(x, lin):
    """x bf16 [MF, K] -> bf16 [MF, N] (engine93hq W4Linear weights)."""
    M, K = x.shape; N = lin.out_features; BN, BK, S = w4cfg(N, K)
    assert N % BN == 0 and K % (S * BK) == 0 and M in (32, 64, 128, 256)
    ct, sct, zt = _tr(lin)
    Pp = torch.empty(S, M, N, device=x.device, dtype=torch.float32)
    _w4mm[(N // BN, S)](x.contiguous(), ct, sct, zt, lin.sv, Pp, N, K, K // S, M=M, BN=BN, BK=BK, num_warps=8, num_stages=2, enable_fp_fusion=False)
    o = Pp[0]
    for s in range(1, S): o = o + Pp[s]                     # fixed order
    return o.to(torch.bfloat16)


W4MODE = os.environ.get('E98F_W4', 'tri')                   # 'tri' = packed GEMM above; 'deq' = engine93hq path (deq + F.linear) at MF rows


def _w4_forward(self, x):
    if ON['w4'] and W4MODE == 'tri' and x.numel() // x.shape[-1] == MF:
        return w4mm(x.reshape(MF, -1), self).view(*x.shape[:-1], self.out_features)
    return F.linear(x, self.dense())


Q.W4Linear.forward = _w4_forward


# ================================================================================================ in-place state dicts (CUDA graph)
class InplaceDict(dict):
    def __setitem__(s, k, v):
        old = s.get(k)
        if torch.is_tensor(old) and torch.is_tensor(v) and old.shape == v.shape and old.dtype == v.dtype and old.data_ptr() != v.data_ptr():
            old.copy_(v); return
        super().__setitem__(k, v)


# ================================================================================================ engine
class SliceF(P.ArenaSlice):
    def __init__(s, eng, Tmax):
        super().__init__(eng, Tmax)
        s.natt = len(eng.att)
        s.meta_h = torch.zeros(s.natt, MF, 3, dtype=torch.int32)
        s.meta_d = torch.zeros(s.natt, MF, 3, dtype=torch.int32, device=eng.dev)
        s.nsp = (s.Tcap + SPLIT - 1) // SPLIT
        s.graph = None; s._g = None

    def set_meta(s, r):
        for a, i in enumerate(s.e.att):
            if s.rows[r] is None or s.items[r] is None: s.meta_h[a, r] = torch.tensor([16, 16, 32], dtype=torch.int32); continue
            stages, _, cur = s.rows[r][i]; wk, wv, T = stages[cur]; s.meta_h[a, r, 0] = wk; s.meta_h[a, r, 1] = wv; s.meta_h[a, r, 2] = T

    def join(s, r, c1, L):
        super().join(r, c1, L)
        if s.e.use_graph and not getattr(s, '_inplace', False):
            for i in s.e.rec:
                for name in ('conv_states', 'recurrent_states'):
                    setattr(s.cache.layers[i], name, InplaceDict(getattr(s.cache.layers[i], name)))
            s._inplace = True


class EngineF(P.EngineArena):
    slice_cls = SliceF

    def __init__(s, model, specs_of, state_store=None, capture=False, graph=True):
        super().__init__(model, specs_of, state_store=state_store, capture=capture)
        s.use_graph = bool(graph) and state_store is None and not capture
        s.graph_info = dict(captured=0, failed=None, replays=0)
        s.compact = True; s.stats = dict(moves=0, forwards=0)

    # ---- attention: one kernel pair per layer
    def attend(s, module, q, k, v, scaling):
        sl = s._cur_slice; Ly = sl.cache.layers[module.layer_idx]
        _, Hh, _, D = q.shape; Hm = HP.hadamard(D, q.device)
        qr = q[:, :, 0].float() @ Hm
        a = s.att.index(module.layer_idx)
        o = attend_arena(qr, Ly, sl.meta_d[a], s._cur_done, s._cur_lens, scaling, sl.nsp)
        return (o @ Hm.t()).to(q.dtype).unsqueeze(1)

    def _pack_rows(s, sl):
        for r in range(MF):
            if sl.items[r] is None: continue
            n = int(sl.lens[r]); t = s._target(n); d0 = sl.done.get(r, 0)
            if t <= d0: continue
            pos = torch.arange(d0, t, device=s.dev) % W; ch = False
            for i in s.att:
                Ly = sl.cache.layers[i]; stages, until, cur = sl.rows[r][i]; new = S8.stage_of(n, until)
                if new > cur:
                    wk, wv, T = stages[cur]
                    K = Ly.get(r, 'K', wk, T, d0); V = Ly.get(r, 'V', wv, T, d0)
                    for x in range(cur + 1, new + 1):
                        w = stages[x][0]
                        if w < 16 and d0: K = S8._fqK(K, w); V = S8._fqV(V, w)
                    wk, wv, T = stages[new]; Ly.clear(r)
                    if d0: Ly.put_all(r, 'K', wk, T, K); Ly.put_all(r, 'V', wv, T, V)
                    sl.rows[r][i][2] = new; ch = True
                wk, wv, T = stages[sl.rows[r][i][2]]
                Ly.put(r, 'K', wk, T, Ly.wk[r][:, pos], d0); Ly.put(r, 'V', wv, T, Ly.wv[r][:, pos], d0)
            sl.done[r] = t
            if ch: sl.set_meta(r)

    def _fwd(s, sl):
        ON['w4'] = True
        try: return s._forward(sl)
        finally: ON['w4'] = False

    @torch.no_grad()
    def step(s, sl, toks):
        if s.state_store: s.state_store.begin_step(sl)
        if not hasattr(sl, 'lens_dev'):
            sl.lens_dev = torch.zeros(MF, dtype=torch.long, device=s.dev); sl.toks_dev = torch.zeros(MF, dtype=torch.long, device=s.dev)
        sl.lens_dev.copy_(sl.lens); sl.toks_dev.copy_(toks)
        sl.done_dev.copy_(torch.tensor([sl.done.get(r, 0) if sl.items[r] is not None else 0 for r in range(MF)]))
        sl.meta_d.copy_(sl.meta_h)
        for i in s.att: sl.cache.layers[i].lens = sl.lens_dev
        s._cur_lens, s._cur_done, s._cur_slice = sl.lens_dev, sl.done_dev, sl; H._State.active = s; s.nch = 1
        try:
            if s.use_graph and s.graph_info['failed'] is None: lg = s._graph_step(sl)
            else: lg = s._fwd(sl).clone()
        finally:
            H._State.active = None
            if s.state_store: s.state_store.cur = None
        s.stats['forwards'] += 1
        for r in range(MF):
            if sl.items[r] is not None: sl.lens[r] += 1
        s._pack_rows(sl)
        return lg

    def _graph_step(s, sl):
        if sl.graph is None:
            st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st): eager = s._fwd(sl)          # warm-up = this step's real result
            torch.cuda.current_stream().wait_stream(st)
            out = eager.clone()
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g): sl._gout = s._fwd(sl)     # capture runs no kernel
                sl.graph = g; s.graph_info['captured'] += 1
            except Exception as ex:   # noqa: BLE001
                s.graph_info['failed'] = repr(ex)[:400]; torch.cuda.synchronize()
            return out
        sl.graph.replay(); s.graph_info['replays'] += 1
        return sl._gout.clone()

    # ---- row move (compaction)
    def _move(s, a, r, b, r2):
        for i in s.att:
            La, Lb = a.cache.layers[i], b.cache.layers[i]
            for x in ('ak', 'av', 'wk', 'wv'): getattr(Lb, x)[r2].copy_(getattr(La, x)[r])
        for i in s.rec:
            for name in ('conv_states', 'recurrent_states'):
                da, db = getattr(a.cache.layers[i], name), getattr(b.cache.layers[i], name)
                for k, x in da.items():
                    if torch.is_tensor(x): db[k][r2].copy_(x[r])
        if s.state_store is not None:
            for j, d in a.state['S'].items():
                for n, t in d.items():
                    if n != 'bits': b.state['S'][j][n][r2].copy_(t[r])
        b.rows[r2] = copy.deepcopy(a.rows[r]); b.items[r2] = a.items[r]; b.lens[r2] = a.lens[r]; b.done[r2] = a.done[r]
        b.set_meta(r2)
        a.items[r] = None; a.lens[r] = 0; a.done.pop(r, None); a.rows[r] = None; a.set_meta(r)
        s.stats['moves'] += 1

    def can_compact(s):
        st = s.state_store
        if st is None: return True
        return st.kind == 'HQ' or getattr(st, 'pw', None) is None        # S2's PW queue is per slice: never moved

    # ---- driver: batched sampling, compaction
    def run(s, items, B, Tmax, choose_batch, on_done=None, log=None):
        """choose_batch(lg [n, V] fp32, [(item, n_generated)]) -> list of token ids. B items resident."""
        nsl = (B + MF - 1) // MF; caps = [min(MF, B - k * MF) for k in range(nsl)]
        sls = [s.slice_cls(s, Tmax) for _ in range(nsl)]; q = list(items); nxt = {}; t0 = time.time(); steps = 0

        def admit(sl, r):
            it = q.pop(0); c1, lg = s.prefill(it['ids']); sl.join(r, c1, len(it['ids'])); del c1
            it['_gen'] = []; sl.items[r] = it; sl.set_meta(r)
            tok = choose_batch(lg.view(1, -1), [(it, 0)])[0]
            it['_gen'].append(tok); nxt[(id(sl), r)] = tok
            if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(sl, r)

        def fin(sl, r):
            it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); nxt.pop((id(sl), r), None); sl.set_meta(r)
            if on_done: on_done(it)

        for k, sl in enumerate(sls):
            for r in range(caps[k]):
                if q: admit(sl, r)
        while any(it is not None for sl in sls for it in sl.items):
            for k, sl in enumerate(sls):
                if all(it is None for it in sl.items): continue
                toks = torch.full((MF,), s.pad_id, dtype=torch.long)
                act = [r for r in range(MF) if sl.items[r] is not None]
                for r in act: toks[r] = nxt[(id(sl), r)]
                lg = s.step(sl, toks); steps += 1
                tk = choose_batch(lg, [(sl.items[r], len(sl.items[r]['_gen'])) if sl.items[r] is not None else None for r in range(MF)])
                for r in act:
                    it = sl.items[r]; tok = tk[r]
                    it['_gen'].append(tok); nxt[(id(sl), r)] = tok
                    if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(sl, r)
                for r in range(caps[k]):
                    if sl.items[r] is None and q: admit(sl, r)
            if s.compact and not q and len(sls) > 1 and s.can_compact():
                for kb in range(len(sls) - 1, 0, -1):
                    src = sls[kb]; rows = [r for r in range(MF) if src.items[r] is not None]
                    if not rows: continue
                    free = [(sl, r) for sl in sls[:kb] for r in range(MF) if sl.items[r] is None]
                    if len(free) < len(rows): break
                    for r, (dst, r2) in zip(rows, free):
                        key = (id(src), r); tok = nxt.pop(key); s._move(src, r, dst, r2); nxt[(id(dst), r2)] = tok
            if log and steps % 500 == 0: log(f'[e98f] calls {steps} {time.time() - t0:.0f}s')
        s._cur_slice = None                                   # exec_10 fix: the last slice (~32 GB at MF 128) stayed referenced after run()
        if s.state_store is not None: s.state_store.cur = None
        return dict(calls=steps, wall=time.time() - t0, moves=s.stats['moves'])


def build(model, tok, att, label, kv_pick, state, capture=False, check=False, graph=True):
    """packed98.build with EngineF. label 'U16' = BF16 KV (arena width 16 everywhere)."""
    import contextlib
    import gen98 as G98
    if label == 'U16': specs_of = lambda L: S8.specs_static(att, [16] * len(att), [16] * len(att))
    else: specs_of = lambda L: G98.kv_specs(label, kv_pick, att, L)
    method = st = None; ctx = contextlib.nullcontext
    if isinstance(state, (tuple, list)):
        bits, ef = state; assert not ef
        if bits < 16: st = P.StateStore(None, model, 'HQ', hq_bits=bits, check=check)
    elif state is not None:
        assert state in ('S2_GGA_PW', 'S3_GGA44'), state
        method = G98.S98.make_method(state, model, tok); st = P.StateStore(None, model, state, method=method, check=check)
        import statequant as sq
        ctx = lambda: sq.apply(model, method)
    eng = EngineF(model, specs_of, state_store=st, capture=capture, graph=graph)
    if st: P.attach_state(eng, st)
    eng.gdn = 0
    if st is None and os.environ.get('E98F_GDN', '0') == '1':          # 7. fused one-token gated delta rule (code/gdn98f.py); rows with a state codec keep HF's path
        import gdn98f
        eng.gdn = gdn98f.install(model, check=os.environ.get('E98F_GDN_CHECK') == '1')
    return eng, ctx


# ================================================================================================ sampling (all rows at once)
class Sampler:
    """production sampler of packed98 / E-0097, batched. mode 'prod': entropy, margin, lp of the drawn token; 'top2': top-2 logits."""
    def __init__(s, mode='prod'):
        from sampler import reference_warpers
        s.warp = reference_warpers(); s.mode = mode

    def __call__(s, lg, rows):
        from sampler import inverse_cdf
        n = lg.shape[0]; S_ = lg.float().reshape(n, -1)
        u = torch.zeros(n, dtype=torch.float64)
        for r, x in enumerate(rows):
            if x is not None: u[r] = torch.rand(1, generator=x[0]['gen'], dtype=torch.float64)[0]
        tv = torch.topk(S_, 2, -1).values
        pr = torch.softmax(s.warp(None, S_), -1); j = inverse_cdf(pr, u)
        if s.mode == 'prod':
            lp = torch.log_softmax(S_, -1); ent = -(lp.exp() * lp).sum(-1)
            lpj = torch.log(pr.gather(1, j[:, None])[:, 0].clamp_min(1e-30))
            res = torch.stack([ent.double(), (tv[:, 0] - tv[:, 1]).double(), lpj.double(), j.double()], 1).cpu()
            out = []
            for r, x in enumerate(rows):
                if x is None: out.append(None); continue
                it = x[0]; it['ent'].append(float(res[r, 0])); it['marg'].append(float(res[r, 1])); it['lp'].append(float(res[r, 2])); out.append(int(res[r, 3]))
            return out
        res = torch.cat([tv.double(), j.double()[:, None]], 1).cpu(); out = []
        for r, x in enumerate(rows):
            if x is None: out.append(None); continue
            x[0]['top'].append((float(res[r, 0]), float(res[r, 1]))); out.append(int(res[r, 2]))
        return out
