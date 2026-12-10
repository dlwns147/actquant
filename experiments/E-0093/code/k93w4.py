"""E-0093 step 14: batch-invariant packed W{2,3,4}A16 GEMM for the dense engine (Qwen3-8B, search_tf5 AWQ table weights).

Weights. search_tf5's apply_awq folds the AWQ scales into the previous op and then calls pseudo_quantize_tensor (bf16, g128,
asymmetric, clipped): W_fake = bf16((clamp(round(w / s) + z, 0, 2^b - 1) - z) * s), s / z bf16 per (row, 128-group).
`capture()` wraps that call during ev.sample(arch), keeps c (uint8), s (bf16), z (bf16 integer) for every linear in apply_awq's
order, and `attach()` asserts that bf16((c - z) * s) rebuilds each module's weight bitwise before packing it.

Packed layout (per linear, out N x in K), words int32 with N fastest (coalesced along the output dim):
  b = 4: [K/8,  N], code k at nibble k % 8;            b = 2: [K/16, N], code k at 2 * (k % 16)
  b = 3: [3K/32, N] bit planes per 32 codes: words 3g, 3g+1 = 2-bit planes of codes 0-15 / 16-31 (`c & 3` at 2 * (k % 16)),
         word 3g+2 = 1-bit plane of all 32 (`c >> 2` at k % 32)   (the same planes as engine93sp3 / D-061; no straddling)
  scale bf16 [K/128, N], zero uint8 [K/128, N].

Kernel `_wmm` (decode, M = MF = 32 rows always). Grid (N / BN, S): program (n, s) owns output columns n*BN.. and the K range
[s*K/S, (s+1)*K/S); it loops over that range in BK = 128 steps (one scale / zero row per step), dequantizes the [128, BN] tile in
registers as bf16((float(c) - float(z)) * float(s)) -- bitwise the fake weight -- and runs tl.dot(x[32, 128] bf16, w) with fp32
accumulate. Partials [S, 32, N] fp32 are summed by `_red` in the fixed order s = 0..S-1 (no atomics), then cast to bf16.
BN / S / warps / stages are pinned per (N, K) in CFG (no autotune at run time), so every row's reduction order is a function of
(N, K) only: nothing depends on the other rows' contents, the batch or the step.
Any input whose row count is not 32 (prefill, the deferred-mask re-run) goes through `dense()` + F.linear, i.e. exactly the fake
weight through cuBLAS as in engine93sp3.
"""
import torch, triton, triton.language as tl
import torch.nn.functional as F

MF, BK = 32, 128
ON = dict(decode=False)      # set by engine93sw around its decode body only: prefill / re-runs never take the kernel
# (N, K) -> (BN, S, num_warps, num_stages); pinned from results/s14/smoke/sweep.json (k93w4_unit.py), never tuned at run time
CFG = {(4096, 4096): (64, 8, 4, 3), (1024, 4096): (64, 16, 4, 3), (12288, 4096): (64, 4, 4, 3), (4096, 12288): (64, 16, 4, 3)}
DEFAULT = (64, 8, 4, 3)


def nwords(K, b):
    return {4: K // 8, 2: K // 16, 3: 3 * K // 32}[b]


def pack(c, b):
    """c uint8 [N, K] codes < 2^b -> int32 words [nwords(K, b), N]."""
    N, K = c.shape; c = c.to(torch.int64).T.contiguous()                       # [K, N]
    if b in (2, 4):
        per = 32 // b; c = c.view(K // per, per, N)
        sh = (torch.arange(per, device=c.device) * b).view(1, per, 1)
        w = (c << sh).sum(1)
    else:
        c = c.view(K // 32, 32, N); lo = c & 3; hi = c >> 2
        sh2 = (torch.arange(16, device=c.device) * 2).view(1, 16, 1); sh1 = torch.arange(32, device=c.device).view(1, 32, 1)
        w0 = (lo[:, :16] << sh2).sum(1); w1 = (lo[:, 16:] << sh2).sum(1); w2 = (hi << sh1).sum(1)
        w = torch.stack([w0, w1, w2], 1).view(3 * K // 32, N)
    w = torch.where(w >= 2 ** 31, w - 2 ** 32, w)
    return w.to(torch.int32).contiguous()


def unpack(w, b, K):
    """int32 words -> uint8 codes [N, K] (torch reference)."""
    w = w.to(torch.int64) & 0xFFFFFFFF; N = w.shape[1]
    if b in (2, 4):
        per = 32 // b; sh = (torch.arange(per, device=w.device) * b).view(1, per, 1)
        c = ((w[:, None, :] >> sh) & (2 ** b - 1)).reshape(K, N)
    else:
        w = w.view(K // 32, 3, N); sh2 = (torch.arange(16, device=w.device) * 2).view(1, 16, 1); sh1 = torch.arange(32, device=w.device).view(1, 32, 1)
        lo = torch.cat([(w[:, 0:1] >> sh2) & 3, (w[:, 1:2] >> sh2) & 3], 1); hi = (w[:, 2:3] >> sh1) & 1
        c = (lo | (hi << 2)).reshape(K, N)
    return c.T.to(torch.uint8).contiguous()


@triton.jit
def _wmm(X, WQ, SC, ZP, P, N, K, KS: tl.constexpr, BITS: tl.constexpr, BN: tl.constexpr, BKc: tl.constexpr, M: tl.constexpr):
    pn = tl.program_id(0); ps = tl.program_id(1)
    rn = pn * BN + tl.arange(0, BN); rm = tl.arange(0, M); rk = tl.arange(0, BKc)
    acc = tl.zeros((M, BN), dtype=tl.float32)
    for kb in tl.static_range(0, KS, BKc):
        k0 = ps * KS + kb
        kk = k0 + rk
        x = tl.load(X + rm[:, None] * K + kk[None, :])
        if BITS == 4:
            w = tl.load(WQ + (kk // 8)[:, None] * N + rn[None, :])
            c = (w >> ((kk % 8) * 4)[:, None]) & 15
        elif BITS == 2:
            w = tl.load(WQ + (kk // 16)[:, None] * N + rn[None, :])
            c = (w >> ((kk % 16) * 2)[:, None]) & 3
        else:
            wl = tl.load(WQ + ((kk // 32) * 3 + (kk % 32) // 16)[:, None] * N + rn[None, :])
            wh = tl.load(WQ + ((kk // 32) * 3 + 2)[:, None] * N + rn[None, :])
            c = ((wl >> ((kk % 16) * 2)[:, None]) & 3) | (((wh >> (kk % 32)[:, None]) & 1) << 2)
        g = k0 // BKc
        s = tl.load(SC + g * N + rn).to(tl.float32)
        z = tl.load(ZP + g * N + rn).to(tl.float32)
        wd = ((c.to(tl.float32) - z[None, :]) * s[None, :]).to(tl.bfloat16)
        acc = tl.dot(x, wd, acc)
    tl.store(P + ps * M * N + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _red(P, O, MN, S: tl.constexpr, BL: tl.constexpr):
    i = tl.program_id(0) * BL + tl.arange(0, BL); msk = i < MN
    acc = tl.load(P + i, mask=msk, other=0.0)
    for s in tl.static_range(1, S):
        acc += tl.load(P + s * MN + i, mask=msk, other=0.0)
    tl.store(O + i, acc.to(tl.bfloat16), mask=msk)


@triton.jit
def _deq(WQ, SC, ZP, O, N, K, BITS: tl.constexpr, BN: tl.constexpr, BKc: tl.constexpr):
    pn = tl.program_id(0); pk = tl.program_id(1)
    rn = pn * BN + tl.arange(0, BN); kk = pk * BKc + tl.arange(0, BKc)
    if BITS == 4:
        w = tl.load(WQ + (kk // 8)[:, None] * N + rn[None, :]); c = (w >> ((kk % 8) * 4)[:, None]) & 15
    elif BITS == 2:
        w = tl.load(WQ + (kk // 16)[:, None] * N + rn[None, :]); c = (w >> ((kk % 16) * 2)[:, None]) & 3
    else:
        wl = tl.load(WQ + ((kk // 32) * 3 + (kk % 32) // 16)[:, None] * N + rn[None, :])
        wh = tl.load(WQ + ((kk // 32) * 3 + 2)[:, None] * N + rn[None, :])
        c = ((wl >> ((kk % 16) * 2)[:, None]) & 3) | (((wh >> (kk % 32)[:, None]) & 1) << 2)
    s = tl.load(SC + pk * N + rn).to(tl.float32); z = tl.load(ZP + pk * N + rn).to(tl.float32)
    wd = ((c.to(tl.float32) - z[None, :]) * s[None, :]).to(tl.bfloat16)
    tl.store(O + rn[None, :] * K + kk[:, None], wd)                            # O is [N, K] (nn.Linear layout)


def wmm(x, wq, sc, zp, b, N, K, cfg=None):
    """x bf16 [32, K] contiguous -> bf16 [32, N]."""
    BN, S, nw, ns = cfg or CFG.get((N, K), DEFAULT)
    assert x.shape == (MF, K) and N % BN == 0 and K % (S * BK) == 0
    P = torch.empty(S, MF, N, device=x.device, dtype=torch.float32)
    _wmm[(N // BN, S)](x, wq, sc, zp, P, N, K, KS=K // S, BITS=b, BN=BN, BKc=BK, M=MF, num_warps=nw, num_stages=ns)
    O = torch.empty(MF, N, device=x.device, dtype=torch.bfloat16); BL = 1024
    _red[(triton.cdiv(MF * N, BL),)](P, O, MF * N, S=S, BL=BL)
    return O


def deq(wq, sc, zp, b, N, K):
    O = torch.empty(N, K, device=wq.device, dtype=torch.bfloat16)
    _deq[(N // 64, K // BK)](wq, sc, zp, O, N, K, BITS=b, BN=64, BKc=BK, num_warps=4)
    return O


def deq_torch(wq, sc, zp, b, N, K):
    c = unpack(wq, b, K).float(); s = sc.float().T.repeat_interleave(BK, 1); z = zp.float().T.repeat_interleave(BK, 1)
    return ((c - z) * s).to(torch.bfloat16)


class WQLinear(torch.nn.Module):
    """Packed b-bit linear (no bias). mode 'packed': 32-row inputs -> _wmm, others -> deq + F.linear. mode 'fake': the original
    bf16 weight (kept only when keep_fake) through F.linear."""
    def __init__(s, wq, sc, zp, b, N, K, fake=None):
        super().__init__(); s.wq, s.sc, s.zp, s.b, s.N, s.K, s.fake = wq, sc, zp, b, N, K, fake; s.mode = 'packed'
        s.in_features, s.out_features = K, N

    def dense(s):
        return deq(s.wq, s.sc, s.zp, s.b, s.N, s.K)

    def forward(s, x):
        if s.mode == 'fake':
            return F.linear(x, s.fake)
        sh = x.shape; x2 = x.reshape(-1, s.K)
        if x2.shape[0] == MF and ON['decode']:
            return wmm(x2.contiguous(), s.wq, s.sc, s.zp, s.b, s.N, s.K).view(*sh[:-1], s.N)
        return F.linear(x, s.dense())

    def nbytes(s):
        return s.wq.numel() * 4 + s.sc.numel() * 2 + s.zp.numel()


# ---------------- capture of the AWQ codes during ev.sample(arch) and the swap
class capture:
    """with capture() as cap: model = ev.sample(arch)   -> cap.rec = [(n_bit, c uint8 [N, K], s bf16 [N, K/128], z bf16 [N, K/128])]
    in apply_awq's order (layers, then named nn.Linear order)."""
    def __enter__(s):
        import quant.awq_utils.pre_quant as PQ
        s.PQ = PQ; s.orig = PQ.pseudo_quantize_tensor; s.rec = []
        def wrap(w, n_bit=8, zero_point=True, q_group_size=-1, inplace=False, get_scale_zp=False):
            assert zero_point and q_group_size == BK and not inplace and not get_scale_zp
            out, sc, z = s.orig(w, n_bit=n_bit, zero_point=True, q_group_size=q_group_size, get_scale_zp=True)
            wg = w.reshape(-1, q_group_size); max_int = 2 ** n_bit - 1
            c = torch.clamp(torch.round(wg / sc.reshape(-1, 1)) + z.reshape(-1, 1), 0, max_int)   # the same bf16 ops as the quantizer
            s.rec.append((int(n_bit), c.reshape(w.shape).to(torch.uint8), sc.clone(), z.clone()))
            return out
        PQ.pseudo_quantize_tensor = wrap
        return s

    def __exit__(s, *e):
        s.PQ.pseudo_quantize_tensor = s.orig


LIN = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


def attach(model, rec, keep_fake=True):
    """Replace every quantized nn.Linear of the decoder layers by a WQLinear. Asserts bf16((c - z) * s) == weight bitwise and the
    packed round trip. Returns per-linear info. rec holds the LAST len(layers) * 7 entries (one ev.sample)."""
    layers = model.model.layers; rec = rec[-len(layers) * len(LIN):]; info = []; i = 0
    for li, lay in enumerate(layers):
        mods = [(n, m) for n, m in lay.named_modules() if isinstance(m, torch.nn.Linear)]
        assert [n for n, _ in mods] == list(LIN), [n for n, _ in mods]
        for n, m in mods:
            b, c, sc, z = rec[i]; i += 1
            W = m.weight.data; N, K = W.shape; assert c.shape == (N, K) and m.bias is None
            rebuilt = ((c.reshape(-1, BK).to(torch.bfloat16) - z.reshape(-1, 1)) * sc.reshape(-1, 1)).reshape(N, K)
            nd = int((rebuilt.view(torch.int16) != W.view(torch.int16)).sum())
            assert nd == 0, (li, n, nd)
            zz = z.float(); assert bool((zz == zz.round()).all()) and float(zz.min()) >= 0 and float(zz.max()) <= 2 ** b - 1
            wq = pack(c, b); assert torch.equal(unpack(wq, b, K), c)
            q = WQLinear(wq, sc.reshape(N, K // BK).T.contiguous(), zz.to(torch.uint8).reshape(N, K // BK).T.contiguous(), b, N, K,
                         fake=W if keep_fake else None)
            par, attr = (lay.get_submodule(n.rsplit('.', 1)[0]), n.rsplit('.', 1)[1])
            setattr(par, attr, q); info.append(dict(layer=li, name=n, bits=b, N=N, K=K, bytes=q.nbytes(), fake_bytes=W.numel() * 2))
    assert i == len(rec)
    return info


def set_mode(model, mode):
    for m in model.modules():
        if isinstance(m, WQLinear): m.mode = mode


def drop_fake(model):
    for m in model.modules():
        if isinstance(m, WQLinear): m.fake = None
