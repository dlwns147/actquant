"""E-0093 step 13: engine93hq = engine93hp (code/hyb93hp.py, unchanged; lane s8wf uses it) + four changes, for the E-0091 hybrid arms.

 1. W4 = our AWQ "awqclipstd" (E-0095 q35_4b build, D-059), stored packed: W4Linear holds int32 codes (8 nibbles per word along the
    input dim), fp32 scale and uint8 zero per 128-group, fp32 AWQ column scale sv. Every forward dequantizes it to BF16 with the
    fake build's own float ops, W = bf16(((c - z) * scale) / sv) (Triton kernel, no FMA contraction, IEEE division), then F.linear.
    So the dequantized matrix equals the fake BF16 matrix bitwise (checked per linear) and the GEMM is the same as the fake path's.
 2. KV3 packed as bit planes (D-061, llama.cpp Q3_K style): per group of 32 codes, 3 int32 words = [2-bit plane of codes 0-15,
    2-bit plane of codes 16-31 (code & 3 at shift 2i), 1-bit plane of the 32 codes (code >> 2 at shift i)]. Shift / mask decode,
    no word straddles. K: groups of 32 tokens per channel, V: groups of 32 channels per token (the same grouping as KV2 / KV4).
    Quantisation = E-0080 quant_pack's arithmetic (= e61 fq_asym / fq_masked, checked). Triton kernels qk3 / pv3 with fixed shapes
    and a fixed reduction order. KV2 / KV4 keep E-0080's CUDA kernels. Hadamard rotation as engine93hp.
 3. PACE48 state: NOT packed in this call (see report Step 13): the state stays fp32 with the PACE48 codec applied as fake.
 4. CUDA graph for the PACE arm: the statequant decode wrapper read a CPU position counter and branched on it on the host
    (bool(hit.any()), hit.to(device)) -> capture failed. Here the one-token scan path runs on a device position buffer, computes
    the boundary quantizer every step and keeps it only on rows at a boundary (torch.where), which equals the reference
    (reference: Sq only when some row hits; where / all -> same values on every row). PACE masks are moved to the device once.
    A failed capture now returns the warm-up step's result (it is that step's real output) instead of running the step again.
"""
import os
import torch
import torch.nn.functional as F
import hyb93b as H
import hyb93hp as HP

MF, W, G = HP.MF, HP.W, HP.G
SPLIT_T = HP.SPLIT_T
TREF = 34816      # E-0099 exec_3 (E-0098 exec_7 fix): softmax length and split count of the packed attention are fixed at max(TREF, Tcap), whatever Tmax
TRITON = torch.cuda.is_available() and os.environ.get('E93H_NOTRITON') != '1'

# ================================================================================================ 3-bit bit planes
_SH2 = None


def pack3(c):
    """c int [..., n] codes 0..7, n % 32 == 0 -> int32 [..., n*3/32]: per 32-group [lo(0..15), lo(16..31), hi(0..31)]."""
    sh = c.shape; g = c.reshape(*sh[:-1], -1, 32).to(torch.int32); dev = c.device
    s2 = torch.arange(16, device=dev, dtype=torch.int32) * 2; s1 = torch.arange(32, device=dev, dtype=torch.int32)
    lo = (g & 3).view(*g.shape[:-1], 2, 16)
    wlo = (lo << s2).sum(-1, dtype=torch.int32)                                   # [..., ng, 2]
    whi = ((g >> 2) << s1).sum(-1, dtype=torch.int32)                             # [..., ng]  (bit 31 wraps to the sign: same bits)
    return torch.cat([wlo, whi[..., None]], -1).reshape(*sh[:-1], -1)


def unpack3_codes(w):
    """int32 [..., m] (m % 3 == 0) -> codes [..., m*32/3] int32."""
    sh = w.shape; x = w.reshape(*sh[:-1], -1, 3); dev = w.device
    s2 = torch.arange(16, device=dev, dtype=torch.int32) * 2; s1 = torch.arange(32, device=dev, dtype=torch.int32)
    lo = ((x[..., :2, None] >> s2) & 3).reshape(*x.shape[:-1], 32)
    hi = (x[..., 2:3] >> s1) & 1
    return (lo | (hi << 2)).reshape(*sh[:-1], -1)


def quant_pack3(x):
    """E-0080 quant_pack arithmetic at b = 3, bit-plane words. x [..., n] BF16 -> (int32 [..., 3n/32], mx, mn BF16 [..., n/32])."""
    g = x.float().reshape(*x.shape[:-1], -1, G)
    mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    s = ((mx - mn) / 7).clamp_min(1e-10)
    c = torch.round((g - mn) / s).clamp_(0, 7).to(torch.int32).reshape(*x.shape)
    return pack3(c), mx[..., 0].to(x.dtype), mn[..., 0].to(x.dtype)


def unpack3(code, mx, mn):
    c = unpack3_codes(code).float().view(*mx.shape, G)
    mx, mn = mx.float().unsqueeze(-1), mn.float().unsqueeze(-1)
    s = ((mx - mn) / 7).clamp_min(1e-10)
    return (c * s + mn).to(torch.bfloat16).flatten(-2)


def qpack(x, b):
    return quant_pack3(x) if b == 3 else HP.p80()['quant_pack'](x, b)


def qunpack(c, mx, mn, b):
    return unpack3(c, mx, mn) if b == 3 else HP.p80()['unpack'](c, mx, mn, b)


if TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _deq_w4(C, SC, Z, SV, Wo, NOUT, NIN, NG, BR: tl.constexpr, BC: tl.constexpr):
        r = tl.program_id(0) * BR + tl.arange(0, BR); c = tl.program_id(1) * BC + tl.arange(0, BC)
        m = (r[:, None] < NOUT) & (c[None, :] < NIN)
        wd = tl.load(C + r[:, None] * (NIN // 8) + c[None, :] // 8, mask=m, other=0)
        code = (wd >> ((c[None, :] % 8) * 4)) & 15
        g = c // 128
        sc = tl.load(SC + r[:, None] * NG + g[None, :], mask=m, other=1.0)
        z = tl.load(Z + r[:, None] * NG + g[None, :], mask=m, other=0).to(tl.float32)
        sv = tl.load(SV + c, mask=c < NIN, other=1.0)
        q = (code.to(tl.float32) - z) * sc
        w = tl.div_rn(q, sv[None, :])
        tl.store(Wo + r[:, None] * NIN + c[None, :], w.to(tl.bfloat16), mask=m)

    @triton.jit
    def _qk3(Q, KC, KX, KM, O, scale, INV7, T, TW, TG, D: tl.constexpr, R: tl.constexpr, BT: tl.constexpr):
        kv = tl.program_id(0); t = tl.program_id(1) * BT + tl.arange(0, BT); d = tl.arange(0, D)
        g = t // 32; i = t % 32
        base = KC + kv * D * TW + d[:, None] * TW
        wlo = tl.load(base + (3 * g + i // 16)[None, :]); whi = tl.load(base + (3 * g + 2)[None, :])
        c = ((wlo >> (2 * (i % 16))[None, :]) & 3) | (((whi >> i[None, :]) & 1) << 2)
        mx = tl.load(KX + kv * D * TG + d[:, None] * TG + g[None, :]).to(tl.float32)
        mn = tl.load(KM + kv * D * TG + d[:, None] * TG + g[None, :]).to(tl.float32)
        s = tl.maximum((mx - mn) * INV7, 1e-10)
        k = (c.to(tl.float32) * s + mn).to(tl.bfloat16).to(tl.float32)
        for r in tl.static_range(R):
            q = tl.load(Q + (kv * R + r) * D + d)
            tl.store(O + (kv * R + r) * T + t, tl.sum(q[:, None] * k, axis=0) * scale)

    @triton.jit
    def _pv3(P, LDP, VC, VX, VM, O, INV7, BH, T, DW, DG, D: tl.constexpr, R: tl.constexpr, BT: tl.constexpr, TS: tl.constexpr):
        h = tl.program_id(0); sp = tl.program_id(1); kv = (h // R).to(tl.int64)
        d = tl.arange(0, D); gd = d // 32; i = d % 32
        acc = tl.zeros([D], dtype=tl.float32)
        for t0 in range(sp * TS, (sp + 1) * TS, BT):
            t = (t0 + tl.arange(0, BT)).to(tl.int64)
            row = kv * T + t[:, None]
            wlo = tl.load(VC + row * DW + (3 * gd + i // 16)[None, :]); whi = tl.load(VC + row * DW + (3 * gd + 2)[None, :])
            c = ((wlo >> (2 * (i % 16))[None, :]) & 3) | (((whi >> i[None, :]) & 1) << 2)
            mx = tl.load(VX + row * DG + gd[None, :]).to(tl.float32); mn = tl.load(VM + row * DG + gd[None, :]).to(tl.float32)
            s = tl.maximum((mx - mn) * INV7, 1e-10)
            v = (c.to(tl.float32) * s + mn).to(tl.bfloat16).to(tl.float32)
            p = tl.load(P + h.to(tl.int64) * LDP + t)
            acc += tl.sum(p[:, None] * v, axis=0)
        tl.store(O + (sp.to(tl.int64) * BH + h) * D + d, acc)


def deq_w4_torch(codes, scale, zero, sv, nout, nin):
    sh = torch.arange(0, 32, 4, device=codes.device, dtype=torch.int32)
    c = ((codes.unsqueeze(-1) >> sh) & 15).reshape(nout, nin).float().view(nout, -1, 128)
    q = ((c - zero.float()[..., None]) * scale[..., None]).view(nout, nin)
    return (q / sv.view(1, -1)).to(torch.bfloat16)


def deq_w4(codes, scale, zero, sv, nout, nin):
    if not (TRITON and codes.is_cuda): return deq_w4_torch(codes, scale, zero, sv, nout, nin)
    Wd = torch.empty(nout, nin, dtype=torch.bfloat16, device=codes.device); BR, BC = 32, 128
    _deq_w4[(triton.cdiv(nout, BR), triton.cdiv(nin, BC))](codes, scale, zero, sv, Wd, nout, nin, nin // 128, BR=BR, BC=BC,
                                                          enable_fp_fusion=False)
    return Wd


# torch on CUDA divides by a Python scalar as a multiply by its fp32 reciprocal (div_true_kernel_cuda), so the fake path's
# s = (mx - mn) / 7 is (mx - mn) * fl32(1/7); the kernels use the same product (an IEEE division differed by 1 BF16 ulp in rare
# elements, step-13 fix). Exact fp32 value, passed as an fp32 kernel argument.
_INV7 = float(torch.tensor(1.0, dtype=torch.float32) / 7)


def qk3(q, kc, kx, km, scale, R):
    """q [BHkv*R, D] fp32; kc [BHkv, D, 3T/32] -> scores [BHkv*R, T] fp32."""
    BHkv, D, TW = kc.shape; T = TW * 32 // 3; o = torch.empty(BHkv * R, T, dtype=torch.float32, device=q.device)
    _qk3[(BHkv, T // 32)](q, kc, kx, km, o, float(scale), _INV7, T, TW, T // 32, D=D, R=R, BT=32, enable_fp_fusion=False)
    return o


def pv3(P, vc, vx, vm, R, splits):
    """P [BHkv*R, >=T] fp32 rows; vc [BHkv, T, 3D/32] -> [splits, BHkv*R, D] fp32 partial sums (fixed order)."""
    BHkv, T, DW = vc.shape; D = DW * 32 // 3; BH = BHkv * R; assert T % splits == 0 and (T // splits) % 32 == 0
    o = torch.empty(splits, BH, D, dtype=torch.float32, device=P.device)
    _pv3[(BH, splits)](P, P.stride(0), vc, vx, vm, o, _INV7, BH, T, DW, D // 32, D=D, R=R, BT=32, TS=T // splits, enable_fp_fusion=False)
    return o


# ================================================================================================ W4 packed linears
class W4Linear(torch.nn.Module):
    def __init__(self, nout, nin, codes, scale, zero, sv):
        super().__init__(); self.out_features, self.in_features = nout, nin
        self.register_buffer('codes', codes); self.register_buffer('scale', scale)
        self.register_buffer('zero', zero); self.register_buffer('sv', sv)

    def dense(self):
        return deq_w4(self.codes, self.scale, self.zero, self.sv, self.out_features, self.in_features)

    def forward(self, x):
        return F.linear(x, self.dense())

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.codes, self.scale, self.zero, self.sv))


class W4Swap:
    """Both weight forms on the model: 'fake' = the nn.Linear with the fake BF16 awqclipstd weights, 'packed' = W4Linear."""

    def __init__(s, model, path, keep_fake=True):
        from safetensors import safe_open
        s.model, s.fake, s.packed = model, {}, {}
        m0 = model.model; s.layers = m0.language_model.layers if hasattr(m0, 'language_model') else m0.layers
        with safe_open(path, 'pt', device=str(next(model.parameters()).device)) as f:
            names = sorted({k.rsplit('.', 1)[0] for k in f.keys()})
            for n in names:
                lin = s.layers.get_submodule(n[len('model.layers.'):])
                t = {x: f.get_tensor(f'{n}.{x}') for x in ('codes', 'scale', 'zero', 'sv')}
                s.packed[n] = W4Linear(lin.out_features, lin.in_features, **t)
                if keep_fake: s.fake[n] = lin
        s.mode = 'fake'

    def check(s):
        """dequantized packed == current fake weight, bitwise, per linear -> (n_linears, n_linears_differing, values_differing)."""
        bad = nv = 0
        for n, p in s.packed.items():
            d = int((p.dense().view(torch.int16) != s.fake[n].weight.data.view(torch.int16)).sum()); nv += d; bad += d > 0
        return dict(n=len(s.packed), linears_differ=bad, values_differ=nv)

    def set(s, mode):
        for n in s.packed:
            par, leaf = n[len('model.layers.'):].rsplit('.', 1)
            setattr(s.layers.get_submodule(par), leaf, (s.packed if mode == 'packed' else s.fake)[n])
        s.mode = mode

    def drop_fake(s):
        s.set('packed'); s.fake = {}; torch.cuda.empty_cache()

    def nbytes(s):
        return sum(p.nbytes() for p in s.packed.values())


# ================================================================================================ packed KV with 3-bit
class PKLayerQ(HP.PKLayer):
    def __init__(s, nkv, D, Tcap, b, dev):
        if b != 3:
            super().__init__(nkv, D, Tcap, b, dev); return
        s.b, s.Tcap, s.nkv, s.D = b, Tcap, nkv, D; s.is_initialized = True; s.lens = None
        R_, bf = MF * nkv, torch.bfloat16
        s.kc = torch.zeros(R_, D, Tcap * 3 // 32, dtype=torch.int32, device=dev)
        s.kx = torch.zeros(R_, D, Tcap // G, dtype=bf, device=dev); s.km = torch.zeros_like(s.kx)
        s.vc = torch.zeros(R_, Tcap, D * 3 // 32, dtype=torch.int32, device=dev)
        s.vx = torch.zeros(R_, Tcap, D // G, dtype=bf, device=dev); s.vm = torch.zeros_like(s.vx)
        s.wk = torch.zeros(MF, nkv, W, D, dtype=bf, device=dev); s.wv = torch.zeros_like(s.wk)
        s.keys = s.values = None

    def pack(s, r, d0, t):
        b = s.b; pos = torch.arange(d0, t, device=s.wk.device) % W; rows = slice(r * s.nkv, (r + 1) * s.nkv)
        K = s.wk[r][:, pos]; V = s.wv[r][:, pos]
        s._put(rows, K, V, d0, t)

    def _put(s, rows, K, V, o, e):
        b = s.b
        kc, kx, km = qpack(K.transpose(1, 2), b)
        s.kc[rows, :, o * b // 32:e * b // 32] = kc; s.kx[rows, :, o // G:e // G] = kx; s.km[rows, :, o // G:e // G] = km
        vc, vx, vm = qpack(V, b)
        s.vc[rows, o:e] = vc; s.vx[rows, o:e] = vx; s.vm[rows, o:e] = vm

    def deq_row(s, r, n):
        rows = slice(r * s.nkv, (r + 1) * s.nkv); b = s.b
        K = qunpack(s.kc[rows], s.kx[rows], s.km[rows], b).transpose(1, 2); V = qunpack(s.vc[rows], s.vx[rows], s.vm[rows], b)
        return K[:, :n], V[:, :n]

    def nbytes(s):
        return sum(t.numel() * t.element_size() for t in (s.kc, s.kx, s.km, s.vc, s.vx, s.vm, s.wk, s.wv))


class PKSliceQ(HP.PKSlice):
    def __init__(s, eng, Tmax):
        import arms as A
        s.e = eng; s.cache = A.make_cache(eng.model); s.lens = torch.zeros(MF, dtype=torch.long); s.done = {}
        s.items = [None] * MF; s.lin_init = False; s.graph = None
        s.Tcap = ((Tmax + 1023) // 1024) * 1024
        for i in eng.att: s.cache.layers[i] = PKLayerQ(eng.nkv, eng.hd, s.Tcap, eng.kvb[i], eng.dev)
        s.done_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)
        eng.__dict__.setdefault('_slices', []).append(s)

    def join(s, r, c1, L):
        t = s.e._target(L); ar = torch.arange(t, L)
        for i in s.e.att:
            Ly = s.cache.layers[i]; K, V = HP.rot(c1.layers[i].keys[0]), HP.rot(c1.layers[i].values[0])
            rows = slice(r * Ly.nkv, (r + 1) * Ly.nkv)
            for x in (Ly.kc, Ly.kx, Ly.km, Ly.vc, Ly.vx, Ly.vm): x[rows].zero_()
            Ly.wk[r].zero_(); Ly.wv[r].zero_()
            o = 0
            while o < t:
                e = min(t, o + 4096); PKLayerQ._put(Ly, rows, K[:, o:e], V[:, o:e], o, e); o = e
            Ly.wk[r][:, ar % W] = K[:, t:L]; Ly.wv[r][:, ar % W] = V[:, t:L]
        _join_rec(s, r, c1)
        s.lin_init = True; s.lens[r] = L; s.done[r] = t; s.graph = None

    def nbytes(s):
        kv = sum(s.cache.layers[i].nbytes() for i in s.e.att)
        st = 0
        for i in s.e.rec:
            for name in ('conv_states', 'recurrent_states'):
                for x in getattr(s.cache.layers[i], name).values():
                    if torch.is_tensor(x): st += x.numel() * x.element_size()
        return dict(kv=kv, state=st)


def _join_rec(s, r, c1):
    """hyb93b / engine93hp join, recurrent part (verbatim logic)."""
    import copy
    for i in s.e.rec:
        src = c1.layers[i]
        if not s.lin_init:
            dst = copy.copy(src)
            for name in ('conv_states', 'recurrent_states'):
                d = dict(getattr(src, name))
                for k, x in d.items():
                    if torch.is_tensor(x): d[k] = torch.zeros((MF,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
                setattr(dst, name, d)
            for name, x in list(vars(src).items()):
                if name in ('conv_states', 'recurrent_states'): continue
                if torch.is_tensor(x): setattr(dst, name, x.clone())
                elif isinstance(x, dict): setattr(dst, name, dict(x))
            s.cache.layers[i] = dst
        dst = s.cache.layers[i]
        for name in ('conv_states', 'recurrent_states'):
            for k, x in getattr(src, name).items():
                if torch.is_tensor(x): getattr(dst, name)[k][r].copy_(x[0])


# ================================================================================================ graph-safe PACE decode
class _DevPos:
    pos = None        # device long [MF]: the rows' token counts before this step (set by the engine outside the graph)


def _install_pace_dev():
    import statequant.patch as SP
    if getattr(SP._Carry, '_e93hq', False): return
    orig = SP._Carry.__call__

    def call(self, *args, **kw):
        pos = _DevPos.pos
        if pos is None or self.op.kind == 'step':
            return orig(self, *args, **kw)
        npos = len(args); kw0 = kw; kw = self._kwargs(args, kw); fam, op = self.fam, self.op
        if fam.seq_len(op, kw) != 1:
            return orig(self, *args, **kw0)
        layer = SP._LAYER.get()
        assert self.prepare is None and self.stateful is None and self.out_delta is None
        S = kw.pop(op.state_arg, None); asked = kw.pop(op.final_arg, None) if op.final_arg else None
        assert S is not None
        period, bb = self.sch.decode, self.sch.buffer_bits
        names = fam.seq_args(op, kw, 1); seq = {n: kw[n] for n in names}; keep = {n: x for n, x in kw.items() if n not in seq}
        piece = {n: x[:, 0:1] for n, x in seq.items()}
        raw = None
        if bb:
            raw = dict(piece); self._round_buffer(piece, bb)
        o, S = fam.call(op, self.orig, piece, keep, S, npos, raw)
        p1 = pos + 1; hit = (p1 % period == 0) & (p1 > 0)
        full = {**keep, **piece}
        Sq = fam.state_out(self.boundary(fam.state_in(S, full), layer, SP.Piece(full, fam, layer, S, p1)), S, full)
        S = torch.where(hit.view(-1, 1, 1, 1), Sq, S)
        return fam.result(op, torch.cat([o], dim=1), S, asked)
    SP._Carry.__call__ = call; SP._Carry._e93hq = True


# ================================================================================================ engine
class EnginePKQ(HP.EnginePK):
    slice_cls = PKSliceQ

    def __init__(s, model, kvb, pace_on=False, graph=False, pace=None):
        super().__init__(model, kvb=kvb, pace_on=pace_on, graph=graph)
        s.pos_dev = torch.zeros(MF, dtype=torch.long, device=s.dev)
        if pace_on:
            _install_pace_dev()
            if pace is not None:
                for k in list(pace.masks): pace.masks[k] = pace.masks[k].to(s.dev)

    def _attend_b(s, module, q, k, v, scaling):
        """copy of hyb93hp.EnginePK.attend (E-0093, unchanged) for the 2 / 4-bit kernels with the E-0098 Tmax fix: softmax length and split count fixed at max(TREF, Tcap)."""
        Ly = s._cur_slice.cache.layers[module.layer_idx]; A_, Hh, _, D = q.shape; nkv = Ly.nkv; R_ = Hh // nkv
        lens = s._cur_lens; done = s._cur_done; Hm = HP.hadamard(D, q.device)
        qr = q[:, :, 0].float() @ Hm
        ar = torch.arange(Ly.Tcap, device=q.device)
        if q.is_cuda:
            sc = HP.H_ext().qk_packed(qr.reshape(-1, D).contiguous(), Ly.kc, Ly.kx, Ly.km, Ly.b, G, float(scaling))
        else:
            Kd = HP.p80()['unpack'](Ly.kc, Ly.kx, Ly.km, Ly.b).float()
            sc = (qr.reshape(MF * nkv, R_, D) @ Kd).reshape(MF * Hh, -1) * scaling
        sc = torch.where((ar[None] < done[:, None])[:, None], sc.view(MF, Hh, -1), float('-inf')).view(MF * Hh, -1)
        ws = (qr.view(MF, nkv, R_, D) @ Ly.wk.float().transpose(-1, -2)) * scaling
        j = torch.arange(W, device=q.device)
        wvalid = ((j[None] - done[:, None]) % W) <= (lens - done)[:, None]
        ws = torch.where(wvalid[:, None, None], ws, float('-inf')).reshape(MF * Hh, W)
        Tf = max(TREF, Ly.Tcap)
        if Tf > Ly.Tcap: sc = torch.cat([sc, sc.new_full((sc.shape[0], Tf - Ly.Tcap), float('-inf'))], -1)
        P = torch.softmax(torch.cat([sc, ws], -1), -1)
        if q.is_cuda:
            part = HP.H_ext().pv_packed(P, Ly.vc, Ly.vx, Ly.vm, Ly.b, G, Ly.Tcap // SPLIT_T)
            if Tf > Ly.Tcap: part = torch.cat([part, part.new_zeros((Tf // SPLIT_T - part.shape[0],) + tuple(part.shape[1:]))], 0)
            o = part.sum(0)
        else:
            Vd = HP.p80()['unpack'](Ly.vc, Ly.vx, Ly.vm, Ly.b).float()
            o = (P[:, :Ly.Tcap].reshape(MF * nkv, R_, -1) @ Vd).reshape(MF * Hh, D)
        o = o.view(MF, nkv, R_, D) + P[:, Tf:].reshape(MF, nkv, R_, W) @ Ly.wv.float()
        return (o.reshape(MF, Hh, D) @ Hm.t()).to(q.dtype).unsqueeze(1)

    def attend(s, module, q, k, v, scaling):
        Ly = s._cur_slice.cache.layers[module.layer_idx]
        if Ly.b != 3: return s._attend_b(module, q, k, v, scaling)
        A_, Hh, _, D = q.shape; nkv = Ly.nkv; R_ = Hh // nkv
        lens = s._cur_lens; done = s._cur_done; Hm = HP.hadamard(D, q.device)
        qr = q[:, :, 0].float() @ Hm
        ar = torch.arange(Ly.Tcap, device=q.device)
        if TRITON and q.is_cuda:
            sc = qk3(qr.reshape(-1, D).contiguous(), Ly.kc, Ly.kx, Ly.km, scaling, R_)
        else:
            Kd = unpack3(Ly.kc, Ly.kx, Ly.km).float()
            sc = (qr.reshape(MF * nkv, R_, D) @ Kd).reshape(MF * Hh, -1) * scaling
        sc = torch.where((ar[None] < done[:, None])[:, None], sc.view(MF, Hh, -1), float('-inf')).view(MF * Hh, -1)
        ws = (qr.view(MF, nkv, R_, D) @ Ly.wk.float().transpose(-1, -2)) * scaling
        j = torch.arange(W, device=q.device)
        wvalid = ((j[None] - done[:, None]) % W) <= (lens - done)[:, None]
        ws = torch.where(wvalid[:, None, None], ws, float('-inf')).reshape(MF * Hh, W)
        Tf = max(TREF, Ly.Tcap)
        if Tf > Ly.Tcap: sc = torch.cat([sc, sc.new_full((sc.shape[0], Tf - Ly.Tcap), float('-inf'))], -1)
        P = torch.softmax(torch.cat([sc, ws], -1), -1)
        if TRITON and q.is_cuda:
            part = pv3(P, Ly.vc, Ly.vx, Ly.vm, R_, Ly.Tcap // SPLIT_T)
            if Tf > Ly.Tcap: part = torch.cat([part, part.new_zeros((Tf // SPLIT_T - part.shape[0],) + tuple(part.shape[1:]))], 0)
            o = part.sum(0)
        else:
            Vd = unpack3(Ly.vc, Ly.vx, Ly.vm).float()
            o = (P[:, :Ly.Tcap].reshape(MF * nkv, R_, -1) @ Vd).reshape(MF * Hh, D)
        o = o.view(MF, nkv, R_, D) + P[:, Tf:].reshape(MF, nkv, R_, W) @ Ly.wv.float()
        return (o.reshape(MF, Hh, D) @ Hm.t()).to(q.dtype).unsqueeze(1)

    @torch.no_grad()
    def step(s, sl, toks):
        if not hasattr(sl, 'lens_dev'):
            sl.lens_dev = torch.zeros(MF, dtype=torch.long, device=s.dev); sl.toks_dev = torch.zeros(MF, dtype=torch.long, device=s.dev)
        sl.lens_dev.copy_(sl.lens); sl.toks_dev.copy_(toks)
        sl.done_dev.copy_(torch.tensor([sl.done.get(r, 0) if sl.items[r] is not None else 0 for r in range(MF)]))
        for i in s.att: sl.cache.layers[i].lens = sl.lens_dev
        if s.pace_on:
            s.pos_dev.copy_(sl.lens); _DevPos.pos = s.pos_dev
        s._cur_lens, s._cur_done, s._cur_slice = sl.lens_dev, sl.done_dev, sl; H._State.active = s; s.nch = 1
        try:
            if s.use_graph and s.dev.type == 'cuda' and s.graph_info['failed'] is None:
                lg = s._graph_step(sl)
            else:
                lg = s._forward(sl).clone()
        finally:
            H._State.active = None; _DevPos.pos = None
        for r in range(MF):
            if sl.items[r] is not None: sl.lens[r] += 1
        s._pack_rows(sl)
        return lg

    def _graph_step(s, sl):
        if sl.graph is None:
            if getattr(sl, '_g', None) is not None:
                sl.graph = sl._g
            else:
                st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st): eager = s._forward(sl)          # warm-up = this step's real result
                torch.cuda.current_stream().wait_stream(st)
                out = eager.clone()
                try:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g): sl._gout = s._forward(sl)    # capture runs no kernel: state untouched
                    sl._g = sl.graph = g; s.graph_info['captured'] += 1
                except Exception as ex:   # noqa: BLE001
                    s.graph_info['failed'] = repr(ex)[:400]; torch.cuda.synchronize()
                return out                                                   # the fix: never run the step a second time
        sl.graph.replay(); s.graph_info['replays'] += 1
        return sl._gout.clone()

    def layout_bytes(s, slices):
        """KV + state bytes held by the given slices (buffers as allocated)."""
        d = dict(kv=0, state=0)
        for sl in slices:
            for k, v in sl.nbytes().items(): d[k] += v
        return d

