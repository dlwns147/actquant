"""E-0098 exec_11: fast packed state stores for engine98f (no host sync, CUDA-graph safe). Kinds:
  S3_GGA44   GGA@44 (E-0067 GGACodec, rtn) on every decode token
  S2_GGA_PW  GGA@44 + PureWrite-S8 (statequant methods_ext.gga.PureWrite, FP8 E4M3 queue of 8 (p, v) pairs)
  BF16       E-0100's Sb (state held bf16 between steps)
What is the same as packed98.StateStore: the prefill (batch 1, statequant reference path), the codec, the stored bytes per head
(b-bit codes in pack_codes' layout, fp16 row / group-32 row factors and fp16 column factors, fp16 pivots, FP8 queue codes + fp32 scales).
What changes (decode steps only):
  1. One flat buffer per layer and slice: codes uint8 [MF, NB], aux fp16 [MF, NA] (row factors, column factors, fp16 pivot heads),
     queue QP / QV uint8 [MF, 8, H, 128] + QPS / QVS fp32 [MF, 8, H]. Per-head offsets are static (from the frozen plan).
  2. Decode: ONE Triton launch per layer for all MF rows and H heads (program = (row, head)): unpack, (r * c) * z, and for PW the
     logical state O + sum_j p_j v_j^T in queue order (no FMA contraction: enable_fp_fusion=False).
  3. Encode: ONE Triton launch per layer: GGACodec.quantize (= statecodecs.fit_codes, rtn) re-implemented per (row, head) tile with IEEE
     division / sqrt and round-half-even, then packed in pack_codes' layout. NOT bitwise guaranteed vs torch: the two row-mean / column-sum
     reductions run in another order (the result is rounded to fp16 after them); check=True counts the differences.
  4. The decode op (HF torch_recurrent_gated_delta_rule, 1 token) is wrapped: the state is decoded into a shared fp32 scratch, HF's own
     function runs on it (unchanged), and the new state is encoded straight into the store. PW's step (statequant PureWrite.prepare /
     output_delta / step) is re-implemented with the queue always 8 long (missing entries = zero pairs, an exact no-op: x + 0 = x) so
     the Python path is the same every step -> CUDA graph. Per-row queue entries move with the row (compaction allowed).
No .item() / nonzero / tolist on the decode path."""
import contextlib, sys
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import packed98 as P

KD = VD = 128
M_PW = 8
import os
ENC_MODE = os.environ.get('E98G_ENC', 'exact')          # 'exact' (default: torch reductions, bitwise) | 'fused' (one kernel, other summation order)


@triton.jit
def _half(x):
    return tl.minimum(tl.maximum(x, 5.960464477539063e-08), 65504.0).to(tl.float16).to(tl.float32)


@triton.jit
def _codes(y, two, qmax):
    z2 = tl.where(y >= 0, 1.0, -1.0) * tl.where(tl.abs(y) >= 2, 3.0, 1.0)
    zr = tl.minimum(tl.maximum(libdevice.rint(y), -qmax), qmax)
    return tl.where(two, z2, zr)


@triton.jit
def _enc(X, SRC16, Wt, META, CODES, AUX, NB, NA, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr):
    pid = tl.program_id(0); r = pid // H; h = pid % H
    b = tl.load(META + h * 4); co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K); vv = tl.arange(0, V); off2 = kk[:, None] * V + vv[None, :]
    base = pid.to(tl.int64) * K * V
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co
    if b == 16:
        x16 = tl.load(SRC16 + base + off2)
        tl.store(AUX + abase + off2, x16.to(tl.float16))
    else:
        x = tl.load(X + base + off2)
        w = tl.load(Wt + h * K + kk)
        two = b == 2
        qmax = tl.where(two, 3.0, ((1 << (b - 1)) - 1).to(tl.float32))
        ax = tl.abs(x)
        mf = tl.sum(ax, 1) * (1.0 / V)                                               # torch mean = sum * (1 / N)
        rf = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mf, 1e-20), w)))             # [K]
        mg = tl.sum(tl.reshape(ax, [K, V // 32, 32]), 2) * (1.0 / 32)
        rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w[:, None])))      # [K, V / 32]
        rgf = tl.reshape(tl.broadcast_to(rg[:, :, None], [K, V // 32, 32]), [K, V])
        rr = tl.where(two, rgf, rf[:, None])
        y0 = tl.div_rn(x, rr)
        c0 = _half(tl.max(tl.div_rn(tl.abs(y0), qmax), 0))                            # [V]
        z = _codes(tl.div_rn(y0, c0[None, :]), two, qmax)
        vq = rr * z
        ww = (w * w)[:, None]
        num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
        c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
        z = _codes(tl.div_rn(y0, c[None, :]), two, qmax)
        off = tl.where(two, (z + 3.0) * 0.5, z + qmax).to(tl.int64)
        sh = (tl.arange(0, 4) * b).to(tl.int64)
        word = tl.sum(tl.reshape(off, [K, V // 4, 4]) << sh[None, None, :], 2)         # disjoint bit fields: sum == or
        nbg = b // 2; RB = (V * b) // 8; g = tl.arange(0, V // 4)
        for j in tl.static_range(4):
            m = (kk[:, None] < K) & (g[None, :] < V // 4) & (j < nbg)
            tl.store(CODES + cbase + kk[:, None] * RB + g[None, :] * nbg + j, ((word >> (8 * j)) & 255).to(tl.uint8), mask=m)
        gi = tl.arange(0, V // 32)
        tl.store(AUX + abase + kk[:, None] * (V // 32) + gi[None, :], rg.to(tl.float16), mask=(kk[:, None] < K) & two)
        tl.store(AUX + abase + kk, rf.to(tl.float16), mask=(kk < K) & (b != 2))
        nr = tl.where(two, K * V // 32, K)
        tl.store(AUX + abase + nr + vv, c.to(tl.float16))


@triton.jit
def _rr_y0_c0(X, R, R2, base, r, h, b, slot, kk, vv, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, N2):
    """the torch-computed row factors (R [MF, H, K], R2 [MF, n2, K, V / 32]) -> x, r_full, y0, c0, qmax, two."""
    two = b == 2
    x = tl.load(X + base + kk[:, None] * V + vv[None, :])
    rf = tl.load(R + (r * H + h).to(tl.int64) * K + kk)
    s2 = tl.maximum(slot, 0)
    rg = tl.load(R2 + ((r * N2 + s2).to(tl.int64) * K + kk[:, None]) * (V // 32) + (vv // 32)[None, :], mask=(kk[:, None] < K) & two, other=1.0)
    rr = tl.where(two, rg, rf[:, None])
    qmax = tl.where(two, 3.0, ((1 << (b - 1)) - 1).to(tl.float32))
    y0 = tl.div_rn(x, rr)
    c0 = _half(tl.max(tl.div_rn(tl.abs(y0), qmax), 0))
    return x, rr, y0, c0, qmax, two


@triton.jit
def _enc_a(X, R, R2, Wt, META, P1, P2, N2, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr):
    """products of statecodecs.fit_codes' LS refit: P1 = (ww * vv) * x, P2 = ww * vv^2 (summed over K by torch, as the codec does)."""
    pid = tl.program_id(0); r = pid // H; h = pid % H
    b = tl.load(META + h * 4); slot = tl.load(META + h * 4 + 3)
    kk = tl.arange(0, K); vv = tl.arange(0, V); off2 = kk[:, None] * V + vv[None, :]; base = pid.to(tl.int64) * K * V
    if b != 16:
        x, rr, y0, c0, qmax, two = _rr_y0_c0(X, R, R2, base, r, h, b, slot, kk, vv, H, K, V, N2)
        z = _codes(tl.div_rn(y0, c0[None, :]), two, qmax)
        vq = rr * z; w = tl.load(Wt + h * K + kk); ww = (w * w)[:, None]
        tl.store(P1 + base + off2, (ww * vq) * x); tl.store(P2 + base + off2, ww * (vq * vq))


@triton.jit
def _enc_b(X, SRC16, R, R2, NUM, DEN, META, CODES, AUX, NB, NA, N2, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr):
    pid = tl.program_id(0); r = pid // H; h = pid % H
    b = tl.load(META + h * 4); co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2); slot = tl.load(META + h * 4 + 3)
    kk = tl.arange(0, K); vv = tl.arange(0, V); off2 = kk[:, None] * V + vv[None, :]; base = pid.to(tl.int64) * K * V
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co
    if b == 16:
        tl.store(AUX + abase + off2, tl.load(SRC16 + base + off2).to(tl.float16))
    else:
        x, rr, y0, c0, qmax, two = _rr_y0_c0(X, R, R2, base, r, h, b, slot, kk, vv, H, K, V, N2)
        num = tl.load(NUM + pid.to(tl.int64) * V + vv); den = tl.load(DEN + pid.to(tl.int64) * V + vv)
        c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
        z = _codes(tl.div_rn(y0, c[None, :]), two, qmax)
        off = tl.where(two, (z + 3.0) * 0.5, z + qmax).to(tl.int64)
        sh = (tl.arange(0, 4) * b).to(tl.int64)
        word = tl.sum(tl.reshape(off, [K, V // 4, 4]) << sh[None, None, :], 2)
        nbg = b // 2; RB = (V * b) // 8; g = tl.arange(0, V // 4)
        for j in tl.static_range(4):
            m = (kk[:, None] < K) & (g[None, :] < V // 4) & (j < nbg)
            tl.store(CODES + cbase + kk[:, None] * RB + g[None, :] * nbg + j, ((word >> (8 * j)) & 255).to(tl.uint8), mask=m)
        gi = tl.arange(0, V // 32)
        rg = tl.load(R2 + ((r * N2 + tl.maximum(slot, 0)).to(tl.int64) * K + kk[:, None]) * (V // 32) + gi[None, :], mask=(kk[:, None] < K) & two, other=0.0)
        tl.store(AUX + abase + kk[:, None] * (V // 32) + gi[None, :], rg.to(tl.float16), mask=(kk[:, None] < K) & two)
        rf = tl.load(R + (r * H + h).to(tl.int64) * K + kk)
        tl.store(AUX + abase + kk, rf.to(tl.float16), mask=(kk < K) & (b != 2))
        nr = tl.where(two, K * V // 32, K)
        tl.store(AUX + abase + nr + vv, c.to(tl.float16))


def _thalf(x):
    return x.clamp(2 ** -24, 65504).half().float()


@triton.jit
def _dec(CODES, AUX, META, OUT, OUTO, QP, QPS, QV, QVS, NB, NA, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, M: tl.constexpr):
    pid = tl.program_id(0); r = pid // H; h = pid % H
    b = tl.load(META + h * 4); co = tl.load(META + h * 4 + 1); ao = tl.load(META + h * 4 + 2)
    kk = tl.arange(0, K); vv = tl.arange(0, V); off2 = kk[:, None] * V + vv[None, :]
    base = pid.to(tl.int64) * K * V
    abase = r.to(tl.int64) * NA + ao; cbase = r.to(tl.int64) * NB + co
    full = (kk[:, None] < K) & (vv[None, :] < V)
    if b == 16:
        x = tl.load(AUX + abase + off2).to(tl.float32)
    else:
        two = b == 2
        nbg = b // 2; RB = (V * b) // 8; g = tl.arange(0, V // 4)
        word = tl.zeros([K, V // 4], tl.int64)
        for j in tl.static_range(4):
            m = (kk[:, None] < K) & (g[None, :] < V // 4) & (j < nbg)
            byt = tl.load(CODES + cbase + kk[:, None] * RB + g[None, :] * nbg + j, mask=m, other=0)
            word = word | (byt.to(tl.int64) << (8 * j))
        sh = (tl.arange(0, 4) * b).to(tl.int64)
        c3 = (word[:, :, None] >> sh[None, None, :]) & ((1 << b) - 1)
        code = tl.reshape(c3, [K, V]).to(tl.float32)
        z = tl.where(two, code * 2 - 3, code - ((1 << (b - 1)) - 1).to(tl.float32))
        rg = tl.load(AUX + abase + kk[:, None] * (V // 32) + (vv // 32)[None, :], mask=full & two, other=0.0).to(tl.float32)
        rf = tl.load(AUX + abase + kk, mask=(kk < K) & (b != 2), other=0.0).to(tl.float32)
        nr = tl.where(two, K * V // 32, K)
        cc = tl.load(AUX + abase + nr + vv).to(tl.float32)
        rr = tl.where(two, rg, rf[:, None])
        x = (rr * cc[None, :]) * z
    if M > 0:
        tl.store(OUTO + base + off2, x)
        for j in tl.static_range(M):
            q = (r * M + j) * H + h
            p = tl.load(QP + q * K + kk).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + q)
            v = tl.load(QV + q * V + vv).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QVS + q)
            x = x + p[:, None] * v[None, :]
    tl.store(OUT + base + off2, x)


def fp8_codes(x):
    """-> (uint8 codes, fp32 scale [...]) with codes.float() * scale == statequant fp8_vec(x) bitwise (scale 0 for an all-zero vector)."""
    amax = x.abs().amax(-1, keepdim=True)
    s = amax / torch.full_like(amax, 448.)
    safe = torch.where(s > 0, s, torch.ones_like(s))
    c = (x / safe).clamp(-448., 448.).to(torch.float8_e4m3fn).view(torch.uint8)
    return c, torch.where(s > 0, safe, torch.zeros_like(s))[..., 0]


def fp8_vals(c, s):
    return c.view(torch.float8_e4m3fn).float() * s[..., None]


class Layout:
    """static per-layer layout from the plan's head widths."""
    def __init__(s, bits, w, dev):
        s.bits = [int(b) for b in bits.tolist()]; s.H = len(s.bits); meta = []; co = ao = 0; s.heads = []
        n2 = 0
        for b in s.bits:
            nb = 0 if b == 16 else KD * VD * b // 8
            na = KD * VD if b == 16 else (KD * VD // 32 if b == 2 else KD) + VD
            meta.append([b, co, ao, n2 if b == 2 else -1]); s.heads.append((b, co, ao, nb, na)); co += nb; ao += na; n2 += b == 2
        s.n2 = n2
        s.idx2 = torch.tensor([h for h, b in enumerate(s.bits) if b == 2], dtype=torch.long, device=dev)
        bt = torch.tensor(s.bits, device=dev); s.wb = w.to(dev)[None, :, :, None]
        s.NB, s.NA = max(co, 1), ao
        s.meta = torch.tensor(meta, dtype=torch.int32, device=dev)
        s.w = w.to(dev).float().contiguous()


def _gdn_module(model):
    for m in model.modules():
        if type(m).__name__.endswith('GatedDeltaNet'): return sys.modules[type(m).__module__]


OPNAME = 'torch_recurrent_gated_delta_rule'


def _nh(m):
    return int(getattr(m, 'num_v_heads', 32))


class FastStore(P.StateStore):
    """kind 'S3_GGA44' | 'S2_GGA_PW' | 'BF16'. Engine API of packed98.StateStore (new_slice, begin_prefill, end_prefill, join, begin_step, cur)."""
    graph_ok = True; movable = True

    def __init__(s, model, kind, method=None, check=False):
        s.fast_kind = kind
        if kind == 'BF16':
            s.model, s.kind, s.method, s.bits, s.check = model, 'BF16', None, None, check
            s.cur = None; s.pre = None; s.last = None; s.li_of = {}; s.mism = {}; s.slices = []; s.pw = None
            s.gdn = [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]; s.handles = []
            for j, m in enumerate(s.gdn):
                s.handles.append(m.register_forward_pre_hook(lambda mod, a, j=j: s._before(j)))
                s.handles.append(m.register_forward_hook(lambda mod, a, o, j=j: s._after(j)))
        else:
            super().__init__(None, model, kind, method=method, check=check)
        s.mism = dict(state=0, state_values=0, state_max_abs=0.0, state_heads=0, state_heads_differ=0, codes_differ=0,
                      queue=0, queue_values=0, join=0, join_values=0, steps=0)
        s.dev = next(model.parameters()).device
        s.cur_j = None; s.SS = None; s.SO = None; s.lay = {}
        if kind != 'BF16':
            for li, (b, w) in s.base.plan.items(): s.lay[li] = Layout(b, w, s.dev)
        s.mod = _gdn_module(model); s.wrapped = None; s._busy = False

    # ---- the decode op wrapper (installed outermost, lazily: statequant.apply sets its own carry when its context is entered)
    def install(s):
        cur = getattr(s.mod, OPNAME)
        if getattr(cur, '_state98f', None) is s: return
        s.wrapped = cur
        def fn(*args, **kw):
            if s.cur is None or s._busy: return cur(*args, **kw)
            s._busy = True
            try: return s._decode_op(cur, args, kw)
            finally: s._busy = False
        fn._state98f = s
        setattr(s.mod, OPNAME, fn)

    def _scratch(s, H):
        if s.SS is None:
            s.SS = torch.zeros(P.MF, H, KD, VD, device=s.dev)
            if s.fast_kind == 'S2_GGA_PW': s.SO = torch.zeros_like(s.SS)
        return s.SS

    def new_slice(s):
        sl = dict(S={}, Q={}, n=0)
        for j in range(len(s.gdn)):
            H = _nh(s.gdn[j])
            if s.fast_kind == 'BF16':
                sl['S'][j] = dict(x=torch.zeros(P.MF, H, KD, VD, dtype=torch.bfloat16, device=s.dev))
                continue
            L = s.lay[j]
            d = dict(codes=torch.zeros(P.MF, L.NB, dtype=torch.uint8, device=s.dev), aux=torch.zeros(P.MF, L.NA, dtype=torch.float16, device=s.dev))
            if s.fast_kind == 'S2_GGA_PW':
                d.update(qp=torch.zeros(P.MF, M_PW, L.H, KD, dtype=torch.uint8, device=s.dev), qps=torch.zeros(P.MF, M_PW, L.H, device=s.dev),
                         qv=torch.zeros(P.MF, M_PW, L.H, VD, dtype=torch.uint8, device=s.dev), qvs=torch.zeros(P.MF, M_PW, L.H, device=s.dev))
            sl['S'][j] = d
        s.slices.append(sl); return sl

    def begin_prefill(s):
        s.cur = None; s.pre = {}; s.install()
        if s.fast_kind == 'S2_GGA_PW': s.pw.layers = {}

    def begin_step(s, sl):
        s.install(); s.cur = sl

    def _before(s, j):
        sl = s.cur
        if sl is None: return
        s.cur_j = j
        rs = sl.cache.layers[s.eng_rec[j]].recurrent_states; key = next(iter(rs))
        rs[key] = s._scratch(_nh(s.gdn[j]))

    def _after(s, j):
        if s.cur is None and s.fast_kind != 'BF16': return super()._after(j)

    # ---- codec kernels
    def enc(s, j, d, x, src16):
        L = s.lay[j]; x = x.contiguous(); src16 = src16.contiguous(); n = x.shape[0] * L.H
        if ENC_MODE == 'fused':
            _enc[(n,)](x, src16, L.w, L.meta, d['codes'], d['aux'], L.NB, L.NA, H=L.H, K=KD, V=VD, num_warps=8, enable_fp_fusion=False); return
        # exact: the codec's three reductions in torch on the same shapes as statecodecs.fit_codes (bitwise), the rest in Triton
        R = _thalf((x.abs().mean(-1, keepdim=True).clamp_min(1e-20) / L.wb).sqrt())                 # [B, H, K, 1]
        if L.n2:
            xs = x.index_select(1, L.idx2); xg = xs.reshape(*xs.shape[:-1], -1, 32)
            R2 = _thalf((xg.abs().mean(-1).clamp_min(1e-20) / L.wb.index_select(1, L.idx2)).sqrt()).contiguous()   # [B, n2, K, V / 32]
        else: R2 = R
        R = R.contiguous(); P1 = torch.zeros_like(x); P2 = torch.zeros_like(x)
        _enc_a[(n,)](x, R, R2, L.w, L.meta, P1, P2, max(L.n2, 1), H=L.H, K=KD, V=VD, num_warps=8, enable_fp_fusion=False)
        num = P1.sum(-2, keepdim=True); den = P2.sum(-2, keepdim=True)
        _enc_b[(n,)](x, src16, R, R2, num, den, L.meta, d['codes'], d['aux'], L.NB, L.NA, max(L.n2, 1), H=L.H, K=KD, V=VD, num_warps=8, enable_fp_fusion=False)

    def dec(s, j, d, out, outo=None):
        L = s.lay[j]; pw = 'qp' in d
        if pw: _dec[(P.MF * L.H,)](d['codes'], d['aux'], L.meta, out, outo, d['qp'], d['qps'], d['qv'], d['qvs'], L.NB, L.NA, H=L.H, K=KD, V=VD, M=M_PW, num_warps=8, enable_fp_fusion=False)
        else: _dec[(P.MF * L.H,)](d['codes'], d['aux'], L.meta, out, out, d['codes'], d['codes'], d['codes'], d['codes'], L.NB, L.NA, H=L.H, K=KD, V=VD, M=0, num_warps=8, enable_fp_fusion=False)

    def dec_rows(s, j, d):
        out = torch.empty(P.MF, s.lay[j].H, KD, VD, device=s.dev)
        if 'qp' in d:
            o2 = torch.empty_like(out); s.dec(j, d, out, o2); return o2
        s.dec(j, d, out); return out

    # ---- decode step
    def _decode_op(s, cur, args, kw):
        import statequant.patch as SP
        from statequant.families import Piece
        sl = s.cur; j = s.cur_j; d = sl.state['S'][j]
        if s.fast_kind == 'BF16':
            SS = s._scratch(d['x'].shape[1]); SS.copy_(d['x'])
            o, Sout = cur(*args, **{**kw, 'initial_state': SS, 'output_final_state': True})
            d['x'].copy_(Sout)
            if s.check: s._cmp_bf16(Sout, d['x'])
            return o, SS
        carry = cur; assert isinstance(carry, SP._Carry), type(carry)
        kwn = carry._kwargs(args, kw); op, fam = carry.op, carry.fam; npos = len(args)
        kwn.pop(op.state_arg, None); kwn.pop(op.final_arg, None)
        li = SP._LAYER.get(); assert li == j, (li, j)
        SS = s._scratch(s.lay[j].H)
        if s.fast_kind == 'S3_GGA44':
            s.dec(j, d, SS)
            o, Sout = fam.call(op, carry.orig, kwn, {}, SS, npos)
            s.enc(j, d, Sout, Sout)
            if s.check: s._cmp_codec(j, d, Sout, Sout)
            return o, SS
        # S2: PureWrite (statequant methods_ext.gga.PureWrite.prepare / output_delta / step), queue always M_PW long
        from statequant.methods_ext.hooks import terms
        PW = type(s.pw)
        SO = s.SO; s.dec(j, d, SS, SO)                                        # SO = O, SS = O + sum_j p_j v_j^T (queue order)
        pc = Piece(kwn, fam, j, None, None)
        lg, k, beta, v, _ = terms(pc)
        a, k, beta, q, v = lg[:, 0].exp(), k[:, 0], beta[:, 0].float(), pc.inputs()['q'][:, 0].float(), v[:, 0]
        Pj = [fp8_vals(d['qp'][:, i], d['qps'][:, i]) for i in range(M_PW)]
        Vj = [fp8_vals(d['qv'][:, i], d['qvs'][:, i]) for i in range(M_PW)]
        Ap = [PW._A(p, k, beta, a) for p in Pj]
        Rc = [fp8_codes(x) for x in Ap]; R = [fp8_vals(c, sc) for c, sc in Rc]
        dl = 0.
        for vv, r_, ap in zip(Vj, R, Ap): dl = dl + ((r_ - ap) * q).sum(-1, keepdim=True) * vv
        o, Sout = fam.call(op, carry.orig, kwn, {}, SS, npos)
        o = (o.float() + dl[:, None].reshape(o.shape)).to(o.dtype)
        Om = PW._A(SO, k, beta, a)
        Om = Om + R[0][..., None] * Vj[0][..., None, :]
        s.enc(j, d, Om, Sout)                                                  # pivot heads: fp16 of the full update
        if s.check: s._cmp_codec(j, d, Om, Sout)
        piv = (s.lay[j].meta[:, 0] == 16)
        live = (~piv)[None, :].float()
        cp, sp = fp8_codes(beta[..., None] * k); cv, sv = fp8_codes(v)
        qp_new = torch.stack([c for c, _ in Rc[1:]] + [cp], 1); qps_new = torch.stack([x for _, x in Rc[1:]] + [sp * live], 1)
        qv_new = torch.cat([d['qv'][:, 1:].clone(), cv[:, None]], 1); qvs_new = torch.cat([d['qvs'][:, 1:].clone(), (sv * live)[:, None]], 1)
        if s.check:
            ref_p = [r_ for r_ in R[1:]] + [_fp8_vec(beta[..., None] * k) * live[..., None]]
            got_p = fp8_vals(qp_new, qps_new)
            for i in range(M_PW): s.mism['queue'] += int((got_p[:, i] != ref_p[i]).sum()); s.mism['queue_values'] += ref_p[i].numel()
            ref_v = _fp8_vec(v) * live[..., None]; got_v = fp8_vals(cv, sv * live)
            s.mism['queue'] += int((got_v != ref_v).sum()); s.mism['queue_values'] += ref_v.numel()
        d['qp'].copy_(qp_new); d['qps'].copy_(qps_new); d['qv'].copy_(qv_new); d['qvs'].copy_(qvs_new)
        return o, SS

    # ---- oracle checks (check=True only: they sync)
    def _cmp_codec(s, j, d, x, src16):
        import statecodecs as C
        bits, w = s.base._pd.get((j, s.dev)) or (s.base.plan[j][0].to(s.dev), s.base.plan[j][1].to(s.dev))
        ref, z, r_full, c, integer = C.fit_codes(x, bits, w, s.base.group, None)
        piv = (bits == 16)[None, :, None, None]
        ref = torch.where(piv, src16.half().float(), ref)
        got = s._dec_plain(j, d)
        act = [r for r in range(P.MF) if s.cur.items[r] is not None]
        g, e = got[act], ref[act]
        diff = (g != e)
        s.mism['state'] += int(diff.sum()); s.mism['state_values'] += e.numel(); s.mism['steps'] += 1
        s.mism['state_max_abs'] = max(s.mism['state_max_abs'], float((g - e).abs().max()) if e.numel() else 0.0)
        s.mism['state_heads'] += diff.shape[0] * diff.shape[1]; s.mism['state_heads_differ'] += int(diff.flatten(2).any(-1).sum())

    def _dec_plain(s, j, d):
        dd = {k: v for k, v in d.items() if k in ('codes', 'aux')}
        return s.dec_rows(j, dd)

    def _cmp_bf16(s, Sout, xb):
        act = [r for r in range(P.MF) if s.cur.items[r] is not None]
        g, e = xb[act].float(), Sout[act].to(torch.bfloat16).float()          # independent fake value (E-0100 Bf16Store's check)
        s.mism['steps'] += 1; s.mism['state_values'] += e.numel(); s.mism['state'] += int((g != e).sum())

    # ---- prefill -> store (batch-1 prompt-end codes of the torch codec, packed in the same layout; bitwise)
    def join(s, sl, r, c1):
        st = sl.state
        for j, i in enumerate(s.eng_rec):
            rs = c1.layers[i].recurrent_states; key = next(iter(rs)); x = rs[key]; d = st['S'][j]
            if s.fast_kind == 'BF16':
                d['x'][r] = x[0].to(torch.bfloat16); rs[key] = None; continue
            li = s.li_of[j]; assert li == j
            if s.fast_kind == 'S2_GGA_PW': x = s.prefill_pw[li]['O']
            _, z, r_full, c, bits = s.pre_codes[li]; L = s.lay[j]
            for h, (b, co, ao, nb, na) in enumerate(L.heads):
                if b == 16:
                    d['aux'][r, ao:ao + na] = x[0, h].half().reshape(-1); continue
                off = (z[0, h] + 3) / 2 if b == 2 else z[0, h] + (2 ** (b - 1) - 1)
                d['codes'][r, co:co + nb] = P.pack_codes(off, b).reshape(-1)
                rr = r_full[0, h][:, ::32] if b == 2 else r_full[0, h][:, :1]
                nr = rr.numel()
                d['aux'][r, ao:ao + nr] = rr.half().reshape(-1); d['aux'][r, ao + nr:ao + na] = c[0, h].half().reshape(-1)
            if 'qp' in d:
                for n in ('qp', 'qps', 'qv', 'qvs'): d[n][r] = 0
            if s.check:
                got = s._dec_plain(j, d)[r]
                s.mism['join'] += int((got != x[0]).sum()); s.mism['join_values'] += x[0].numel()
            rs[key] = None

    def bytes_per_seq(s):
        sl = s.slices[0] if s.slices else s.new_slice()
        return sum(t[0].numel() * t.element_size() for d in sl['S'].values() for t in d.values())


def _fp8_vec(x):
    from statequant.methods_ext.gga import fp8_vec
    return fp8_vec(x)
