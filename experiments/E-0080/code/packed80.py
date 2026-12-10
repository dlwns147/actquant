"""E-0080 packed runtime of the hybrid W / KV / state recipes on Qwen3.5-4B.

Weights : PackedLinear = W4 codes (2 per byte) + fp32 scale + uint8 zero per group of 128 + the AWQ column scale; every forward
          unpacks the matrix to BF16 in row blocks (bit-identical to E-0068's dequantized matrix).
KV      : PackedCache pages of <= PAGE tokens. KVb: int32-packed codes + (max, min) BF16 per group of 32 (4 bytes per group, as
          E-0068's formula; max / min rather than scale / zero because they reproduce fq_asym's fp32 grid exactly). KV16: BF16
          pages. Tokens outside complete groups, and the last 32, are the BF16 window (E-0068: target = ((n-32)//32)*32).
State   : fp32 | s8ef (uint8 codes + fp32 scale + int16 zero per 128 + fp32 residual, E-0068's a2) | pace48 (packed at every
          rounding boundary; between boundaries the int8 k/v buffer is stored and replayed on the unpacked state).
Attention reads pages: decode by the CUDA kernels (csrc/packed80.cu); a prefill chunk with history unpacks one batch row of one
          layer at a time and runs SDPA on it.
MODE    : 'packed' (kernels) | 'packed_deq' (pages dequantized + the fp32 torch attention) | 'f32' (dense cache + the same fp32
          torch attention) | 'sdpa' (dense cache, HF sdpa = E-0068's path)."""
import contextlib
import os
import sys

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
import transformers.models.qwen3_5.modeling_qwen3_5 as MQ

from hybridquant.quant import fake_quant  # noqa: F401  (reference arithmetic of S8EF)
import statequant.patch as SP

G = 32
PAGE = 4096
STATE_G = 128
_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        maj, mi = torch.cuda.get_device_capability()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{maj}.{mi}")
        b = os.path.expanduser("~/.cache/e80_packed")
        os.makedirs(b, exist_ok=True)
        _EXT = load(name="e80_packed", sources=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc/packed80.cu")],
                    build_directory=b, extra_cuda_cflags=["-O3", "-std=c++17", "--expt-relaxed-constexpr"], extra_cflags=["-O3"])
    return _EXT


# ------------------------------------------------------------------------------------------------ weights
class PackedLinear(torch.nn.Module):
    ROWS = 1024

    def __init__(self, lin, codes, scale, zero, col):
        super().__init__()
        assert lin.bias is None
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.register_buffer("codes", codes); self.register_buffer("scale", scale)
        self.register_buffer("zero", zero); self.register_buffer("col", col)

    def dense(self):
        W = torch.empty(self.out_features, self.in_features, dtype=torch.bfloat16, device=self.codes.device)
        for a in range(0, self.out_features, self.ROWS):
            c = self.codes[a:a + self.ROWS]
            x = torch.stack((c & 15, c >> 4), -1).view(c.shape[0], -1, 128).float()
            x = (x.sub_(self.zero[a:a + self.ROWS, :, None])).mul_(self.scale[a:a + self.ROWS, :, None]).view(c.shape[0], -1)
            if self.col is not None:
                x = x.div_(self.col)
            W[a:a + self.ROWS] = x
        return W

    def forward(self, x):
        return F.linear(x, self.dense())


def load_w4(model, path, packed=True):
    """Replace the 200 decoder linears by PackedLinear (packed) or by their dequantized BF16 values (the fake path)."""
    from safetensors import safe_open
    n = 0
    with safe_open(path, "pt", device="cuda") as f:
        keys = set(f.keys())
        for name in sorted({k.rsplit(".", 1)[0] for k in keys}):
            par, leaf = name.rsplit(".", 1)
            par = model.get_submodule(par)
            t = {x: (f.get_tensor(f"{name}.{x}") if f"{name}.{x}" in keys else None) for x in ("codes", "scale", "zero", "col")}
            p = PackedLinear(getattr(par, leaf), **t)
            if packed:
                setattr(par, leaf, p)
            else:
                getattr(par, leaf).weight.data = p.dense()
            n += 1
    torch.cuda.empty_cache()
    return n


# ------------------------------------------------------------------------------------------------ KV codes
def _sh(b, dev):
    return torch.arange(0, 32, b, device=dev, dtype=torch.int32)


def quant_pack(x, b):
    """x [..., n] BF16, groups of 32 along the last dim -> int32 codes [..., n*b/32], mx, mn BF16 [..., n/32]."""
    g = x.float().reshape(*x.shape[:-1], -1, G)
    mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    s = ((mx - mn) / (2 ** b - 1)).clamp_min(1e-10)
    c = torch.round((g - mn) / s).clamp_(0, 2 ** b - 1).to(torch.int32)
    c = c.view(*x.shape[:-1], -1, 32 // b)
    return (c << _sh(b, x.device)).sum(-1, dtype=torch.int32), mx[..., 0].to(x.dtype), mn[..., 0].to(x.dtype)


def unpack(code, mx, mn, b):
    c = ((code.unsqueeze(-1) >> _sh(b, code.device)) & (2 ** b - 1)).float().view(*mx.shape, G)
    mx, mn = mx.float().unsqueeze(-1), mn.float().unsqueeze(-1)
    s = ((mx - mn) / (2 ** b - 1)).clamp_min(1e-10)
    return (c * s + mn).to(torch.bfloat16).flatten(-2)


class Page:
    """n tokens of one layer: b < 16: kc [B,h,D,n*b/32], kx / km [B,h,D,n/32], vc [B,h,n,D*b/32], vx / vm [B,h,n,D/32]."""
    F4 = dict(kc=3, kx=3, km=3, vc=2, vx=2, vm=2)

    def __init__(self, K, V, b):
        self.b, self.n = b, K.shape[2]
        if b >= 16:
            self.t = dict(k=K.clone(), v=V.clone())
        else:
            kc, kx, km = quant_pack(K.transpose(2, 3), b)
            vc, vx, vm = quant_pack(V, b)
            self.t = dict(kc=kc, kx=kx, km=km, vc=vc, vx=vx, vm=vm)

    def extend(self, o):
        for k in self.t:
            self.t[k] = torch.cat([self.t[k], o.t[k]], self.F4.get(k, 2))
        self.n += o.n

    def deq(self, row=None):
        t = self.t if row is None else {k: x[row:row + 1] for k, x in self.t.items()}
        if self.b >= 16:
            return t["k"], t["v"]
        return unpack(t["kc"], t["kx"], t["km"], self.b).transpose(2, 3), unpack(t["vc"], t["vx"], t["vm"], self.b)


class KVLayer:
    def __init__(self, b):
        self.b, self.pages, self.wk, self.wv = b, [], None, None

    @property
    def n(self):
        return sum(p.n for p in self.pages) + (0 if self.wk is None else self.wk.shape[2])

    def append(self, k, v):
        """Window + new tokens; complete groups before the last 32 tokens go to the pages."""
        wk = k if self.wk is None else torch.cat([self.wk, k], 2)
        wv = v if self.wv is None else torch.cat([self.wv, v], 2)
        m = (wk.shape[2] - G) // G * G if wk.shape[2] > G else 0
        o = 0
        while o < m:
            last = self.pages[-1] if self.pages and self.pages[-1].b == self.b and self.pages[-1].n < PAGE else None
            e = min(m, o + PAGE - (last.n if last else 0))
            p = Page(wk[:, :, o:e], wv[:, :, o:e], self.b)
            if last:
                last.extend(p)
            else:
                self.pages.append(p)
            o = e
        self.wk, self.wv = wk[:, :, m:].clone(), wv[:, :, m:].clone()

    def requant(self, b):
        """KV4 -> KV2 (or KV16 -> KVb) of every stored page, from the stored values, one page at a time."""
        self.b = b
        for i, p in enumerate(self.pages):
            self.pages[i] = Page(*p.deq(), b)

    def dense(self, k=None, v=None):
        ks, vs = [x for x in zip(*(p.deq() for p in self.pages))] if self.pages else ((), ())
        return (torch.cat([*ks, *([self.wk] if self.wk is not None else []), *([k] if k is not None else [])], 2),
                torch.cat([*vs, *([self.wv] if self.wv is not None else []), *([v] if v is not None else [])], 2))


# ------------------------------------------------------------------------------------------------ attention
CUR = {"cache": None, "mode": "sdpa"}
_SDPA = ALL_ATTENTION_FUNCTIONS["sdpa"]
QB = 256


def f32_attn(q, K, V, scaling):
    B, nh, _, D = q.shape
    nk = K.shape[1]
    qs = q[:, :, 0].float() * scaling
    lg = torch.matmul(qs.view(B, nk, nh // nk, D), K.float().transpose(-1, -2))
    p = torch.softmax(lg, -1)
    return torch.matmul(p, V.float()).view(B, nh, D).to(q.dtype)


def kernel_attn(L, q, k, v, scaling):
    B, nh, _, D = q.shape
    nk = k.shape[1]
    qs = q[:, :, 0].float().reshape(B * nh, D).contiguous()
    qg = (qs * scaling).view(B, nk, nh // nk, D)
    wk, wv = torch.cat([L.wk, k], 2), torch.cat([L.wv, v], 2)
    parts = []
    for p in L.pages:
        if p.b >= 16:
            parts.append(torch.matmul(qg, p.t["k"].float().transpose(-1, -2)).view(B, nh, -1))
        else:
            parts.append(ext().qk_packed(qs, p.t["kc"].flatten(0, 1), p.t["kx"].flatten(0, 1), p.t["km"].flatten(0, 1), p.b, G,
                                         float(scaling)).view(B, nh, -1))
    parts.append(torch.matmul(qg, wk.float().transpose(-1, -2)).view(B, nh, -1))
    P = torch.softmax(torch.cat(parts, -1), -1)
    del parts
    o, out = 0, 0
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    for p in L.pages:
        if p.b >= 16:
            out = out + torch.matmul(P[..., o:o + p.n].reshape(B, nk, nh // nk, p.n), p.t["v"].float()).view(B, nh, D)
        else:
            tl = 256 // p.t["vc"].shape[-1]
            ns = max(1, min(max(1, 4 * nsm // (B * nk)), (p.n + 4 * tl - 1) // (4 * tl)))
            r = ext().pv_packed(P[..., o:o + p.n].flatten(0, 1), p.t["vc"].flatten(0, 1), p.t["vx"].flatten(0, 1),
                                p.t["vm"].flatten(0, 1), p.b, G, int(ns))
            out = out + r.sum(0).view(B, nh, D)
        o += p.n
    out = out + torch.matmul(P[..., o:].reshape(B, nk, nh // nk, -1), wv.float()).view(B, nh, D)
    return out.to(q.dtype)


def chunk_attn(L, q, k, v, scaling):
    """A multi-token chunk with history: per batch row, unpack the layer's K / V to BF16 and run SDPA on query blocks."""
    B, nh, t, D = q.shape
    nk = k.shape[1]
    R, past = nh // nk, L.n
    T = past + t
    out = torch.empty(B, t, nh, D, dtype=q.dtype, device=q.device)
    K = torch.empty(1, nk, T, D, dtype=k.dtype, device=k.device)
    V = torch.empty_like(K)
    for b in range(B):
        o = 0
        for p in L.pages:
            x, y = p.deq(b)
            K[:, :, o:o + p.n], V[:, :, o:o + p.n] = x, y
            o += p.n
        n = L.wk.shape[2]
        K[:, :, o:o + n], V[:, :, o:o + n] = L.wk[b], L.wv[b]
        K[:, :, past:], V[:, :, past:] = k[b], v[b]
        for a in range(0, t, QB):
            e = min(t, a + QB)
            m = torch.zeros(e - a, past + e, dtype=q.dtype, device=q.device)
            m[:, past + a:].masked_fill_(torch.ones(e - a, e - a, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
            for r in range(R):
                y = F.scaled_dot_product_attention(q[b:b + 1, r::R, a:e], K[:, :, :past + e], V[:, :, :past + e], attn_mask=m,
                                                   scale=scaling)
                out[b, a:e, r::R] = y[0].transpose(0, 1)
    return out


def attention(module, q, k, v, mask, dropout=0.0, scaling=None, **kw):
    c, mode = CUR["cache"], CUR["mode"]
    B, nh, t, D = q.shape
    if mode == "sdpa" or (t > 1 and (mode == "f32" or c.kv[module.layer_idx].n == 0)):
        y = _SDPA(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kw)
        if mode not in ("sdpa", "f32"):
            c.kv[module.layer_idx].append(k, v)
        return y
    if mode == "f32":
        return f32_attn(q, k, v, scaling)[:, None].contiguous(), None
    L = c.kv[module.layer_idx]
    if t > 1:
        y = chunk_attn(L, q, k, v, scaling)
    elif mode == "packed":
        y = kernel_attn(L, q, k, v, scaling)[:, None]
    else:
        y = f32_attn(q, *L.dense(k, v), scaling)[:, None]
    L.append(k, v)
    return y, None


ALL_ATTENTION_FUNCTIONS["sdpa"] = attention


# ------------------------------------------------------------------------------------------------ cache + state
class S8EF:
    """E-0068 e61.Sess61 state rule, packed: x = S + r; codes = Q8(x) (hybridquant _rtn, groups of 128); r = x - Q8(x) fp32."""

    def __init__(self, S, r=None):
        x = S.float() if r is None else S.float() + r
        g = x.reshape(-1, STATE_G)
        mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
        self.scale = ((mx - mn) / 255).clamp_min(1e-8)
        z = torch.round(-mn / self.scale)
        q = (torch.round(g / self.scale) + z).clamp_(0, 255)
        assert float(z.abs().max()) < 32768
        self.codes, self.zero, self.shape = q.to(torch.uint8), z.to(torch.int16), S.shape
        self.res = x - self.get()

    def get(self):
        return ((self.codes.float() - self.zero) * self.scale).view(self.shape)

    def tensors(self):
        return dict(codes=self.codes, side=[self.scale, self.zero], ef_residual=self.res)


class PaceState:
    """PACE-4/8 state at a rounding boundary: per head int4 (32-row key groups, affine, integer zero point) or int8 + Hadamard."""

    def __init__(self, S, hm, mask):
        self.hm, self.mask, self.shape = hm, mask, S.shape
        # the Hadamard product runs on all heads, as in HeadMix.quantize: its fp32 result depends on the batch shape
        self.parts = [self._enc(S[:, ~mask].float(), hm.lo), self._enc(hm.hi._rot(S.float())[:, mask], hm.hi)]

    @staticmethod
    def _enc(x, q):
        X = q._groups(x)
        qm = 2 ** q.bits - 1
        lo, hi = X.amin(-1, keepdim=True), X.amax(-1, keepdim=True)
        s = ((hi - lo) / qm).clamp_min(1e-12)
        z = torch.round(lo / s)
        assert float(z.abs().max()) < 32768
        c = torch.round((X - z * s) / s).clamp(0, qm).to(torch.uint8)
        if q.bits == 4:
            c = c[..., ::2] | (c[..., 1::2] << 4)
        return c, s, z.to(torch.int16), x.shape

    @staticmethod
    def _dec(e, q):
        c, s, z, sh = e
        if q.bits == 4:
            c = torch.stack((c & 15, c >> 4), -1).flatten(-2)
        return q._ungroup(c.float() * s + z * s, sh)

    def get(self):
        S = torch.empty(self.shape, device=self.mask.device)
        S[:, self.mask] = self._dec(self.parts[1], self.hm.hi)
        S[:, ~self.mask] = 0
        S = self.hm.hi._rot(S, inverse=True)
        S[:, ~self.mask] = self._dec(self.parts[0], self.hm.lo)
        return S

    def tensors(self):
        return dict(codes=[p[0] for p in self.parts], side=[x for p in self.parts for x in p[1:3]])


class PackedCache(DynamicCache):
    def __init__(self, model, kv_bits, state="fp32", pace=None):
        super().__init__(config=model.config.get_text_config())
        kinds = model.config.get_text_config().layer_types
        self.kv = {i: KVLayer(kv_bits) for i, k in enumerate(kinds) if k == "full_attention"}
        self.rec = [i for i, k in enumerate(kinds) if k == "linear_attention"]
        self.state, self.pace = state, pace
        self.st, self.buf = {}, {i: [] for i in self.rec}     # st: layer -> fp32 tensor | S8EF | PaceState
        self.s8_on = False
        self.lay_of = {j: i for j, i in enumerate(self.rec)}   # statequant layer index -> model layer

    # attention layers
    def update(self, k, v, layer_idx, *a, **kw):
        return k, v

    def get_seq_length(self, layer_idx=0):
        return next(iter(self.kv.values())).n

    def requant(self, b):
        for L in self.kv.values():
            L.requant(b)

    # recurrent layers
    def get_recurrent_state(self, layer_idx, state_idx=0):
        s = self.st.get(layer_idx)
        if s is None or torch.is_tensor(s):
            return s
        S = s.get()
        for rec in self.buf[layer_idx]:
            S = PACE["replay"](S, rec)
        return S

    def update_recurrent_state(self, S, layer_idx, state_idx=0, **kw):
        if self.state == "pace48" and isinstance(self.st.get(layer_idx), PaceState):
            return S                                           # packed base + buffer already hold it
        self.st[layer_idx] = S8EF(S, self.st[layer_idx].res if isinstance(self.st.get(layer_idx), S8EF) else None) \
            if self.s8_on else S
        return S

    def set_state(self, kind):
        """fp32 | s8ef (pack now: E-0068's snapshot at the end of the prompt, then after every forward) | pace48."""
        for i in self.rec:
            S = self.get_recurrent_state(i)
            self.st[i] = S8EF(S) if kind == "s8ef" else S
            self.buf[i] = []
        self.s8_on, self.state = kind == "s8ef", kind

    def inventory(self):
        n = lambda x: sum(map(n, x)) if isinstance(x, (list, tuple)) else (0 if x is None else x.numel() * x.element_size())  # noqa: E731
        d = dict(kv_codes=0, kv_minmax=0, kv_bf16_pages=0, kv_window=0, state_fp32=0, state_codes=0, state_side=0,
                 state_ef_residual=0, pace_buffer=0, conv=0)
        for L in self.kv.values():
            for p in L.pages:
                for k, x in p.t.items():
                    d["kv_bf16_pages" if p.b >= 16 else ("kv_codes" if k in ("kc", "vc") else "kv_minmax")] += n(x)
            d["kv_window"] += n([L.wk, L.wv])
        for i in self.rec:
            s = self.st.get(i)
            if torch.is_tensor(s):
                d["state_fp32"] += n(s)
            elif s is not None:
                for k, x in s.tensors().items():
                    d["state_ef_residual" if k == "ef_residual" else f"state_{k}"] += n(x)
            d["pace_buffer"] += sum(n(list(r.values())) for r in self.buf[i])
            d["conv"] += n([x for x in self.layers[i].conv_states.values()] if isinstance(self.layers[i].conv_states, dict)
                           else list(self.layers[i].conv_states))
        return d


# ------------------------------------------------------------------------------------------------ PACE plumbing
PACE = {"replay": None}


@contextlib.contextmanager
def pace_packed(model, pace, cache):
    """statequant.apply(model, pace) (the reference schedule and arithmetic) with its state stored packed in `cache`:
    the int8 k / v of each decoded token are taken inside _round_activation (codes + fp32 scale), the state's codes at each
    boundary; the working state between boundaries is the packed state + a replay of the buffered tokens."""
    import statequant as sq
    stash = []
    o_round, o_quant = SP._round_activation, pace.quantize
    rule = MQ.torch_recurrent_gated_delta_rule
    chunk = MQ.torch_chunk_gated_delta_rule
    masks = {j: m.cuda() for j, m in pace.masks.items()}

    def round_(x, bits):
        assert bits == 8
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127
        c = torch.round(x / sc).clamp(-127, 127)
        stash.append((c.to(torch.int8), sc))
        return c * sc

    def rule_(*a, **kw):
        i = cache.lay_of[SP._LAYER.get()]
        (kc, ks), (vc, vs) = stash
        stash.clear()
        if isinstance(cache.st.get(i), PaceState):
            cache.buf[i].append(dict(kc=kc, ks=ks, vc=vc, vs=vs, g=kw["g"].clone(), beta=kw["beta"].clone()))
        return rule(*a, **kw)

    def chunk_(*a, **kw):
        i = cache.lay_of[SP._LAYER.get()]
        stash.clear()
        cache.st[i], cache.buf[i] = None, []                   # full-precision until the next boundary
        return chunk(*a, **kw)

    def quantize(S, layer):
        i = cache.lay_of[layer]
        s = PaceState(S, pace, masks[layer])
        cache.st[i], cache.buf[i] = s, []
        return s.get().to(S.dtype)

    def replay(S, r):
        k = (r["kc"].float() * r["ks"]).to(torch.bfloat16)
        v = (r["vc"].float() * r["vs"]).to(torch.bfloat16)
        return rule(k, k, v, g=r["g"], beta=r["beta"], initial_state=S, output_final_state=True, use_qk_l2norm_in_kernel=True)[1]
    try:
        SP._round_activation, PACE["replay"] = round_, replay
        pace.__dict__["quantize"] = quantize
        MQ.torch_recurrent_gated_delta_rule, MQ.torch_chunk_gated_delta_rule = rule_, chunk_
        with sq.apply(model, pace):
            yield
    finally:
        SP._round_activation = o_round
        pace.__dict__.pop("quantize", None)
        MQ.torch_recurrent_gated_delta_rule, MQ.torch_chunk_gated_delta_rule = rule, chunk


NOMASK = {"full_attention": None, "linear_attention": None}


@torch.no_grad()
def forward(model, ids, cache, mode="packed"):
    CUR["cache"], CUR["mode"] = cache, mode
    n = cache.get_seq_length() if isinstance(cache, PackedCache) else cache.layers[3].get_seq_length()
    pos = torch.arange(n, n + ids.shape[1], device=ids.device)[None].expand(ids.shape[0], -1)
    return model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1, attention_mask=NOMASK, position_ids=pos).logits[:, -1].float()
