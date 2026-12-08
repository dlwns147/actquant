"""E-0048 (D-031): packed (real low-bit) KIVI decode that reproduces the fake-quant path.

What differed between the packed path (KIVIDynamicCache + kivi_utils.forward_for_kivi_gemv + kivi_gemv) and the fake path
(KIVIFakeCache + SDPA), and what this module does instead (nothing in the shared files changes; `install()` rebinds names):

1. numerics of the decode attention (packed_decode_forward): the old GEMV returned the UNSCALED q.K in the activation
   dtype (bf16: 8 mantissa bits; fp16: overflow above 65504), the residual / sink logits were bf16 matmuls, and the
   probabilities were rounded to bf16 before the V product. Here every logit is fp32 with the scale applied in the
   kernel, softmax is torch's max-subtracted fp32 softmax, and the V product takes fp32 probabilities. The kernels
   dequantise with fake_quant's own arithmetic (bf16(bf16(code * scale) + mn)), so they see the K / V values the
   fake-quant cache holds bit for bit.
2. key mean subtraction (`km`, the "sageattention" centring of the old packed cache): softmax-invariant in exact
   arithmetic and the per-channel codes are unchanged in exact arithmetic, but in bf16 `k - km` is rounded (codes move
   at rounding boundaries) and ThinK's channel score (mean k^2) changes. With fp32 logits it is not needed: dropped, so
   the packed codes are bit-identical to fake_quant's.
3. attention sink: the old packed cache kept round_up(S, residual_length) tokens FP for both K and V; the fake cache keeps
   round_up(S, k_group_size) K tokens and exactly S V tokens. PackedKIVICache keeps the fake-cache lengths (separate
   K / V sink lengths; the decode slices the probabilities by the V lengths).
4. ThinK (K channels): masks are computed as the fake path does (attention forward: uncentred keys of the first T - R
   tokens, query-driven score), pruned channels of the sink tokens are zero (fake: the sink lies inside the masked quant
   slab). V-channel pruning is not supported here (packed V groups along head_dim).
5. quantiser: divides by (scale + 1e-7) like fake_quant (the old packer divided by scale: a constant group gave NaN
   codes whose int32 cast corrupts the neighbouring packed slots).
"""
from typing import Any, Dict, Optional

import torch

from model.KIVICache import _think_key_pruner_query_driven
from model.tf5.caches import TF5KIVIDynamicCache
from quant.kivi_utils import packed_attn as PA

ORIG_FORWARD = None  # model.kivi_utils.forward_for_kivi_gemv before install()
STATS = None  # list -> packed_decode_forward appends max |attention logit| (GPU scalar) per layer call


def quantize_and_pack_last_dim(data: torch.Tensor, group_size: int, bit: int):
    """new_pack.triton_quantize_and_pack_along_last_dim with fake_quant's division (scale + 1e-7), in plain torch ops
    (the same min / max / arithmetic in the data dtype; fewer launches than the two Triton kernels for the 1-token V
    flush of every decode step). Codes are packed little-end first along the last dim, as _pack_along_last_dim does."""
    assert data.dim() == 4
    B, nh, D, T = data.shape
    assert T % group_size == 0
    ng = T // group_size
    x = data.reshape(B, nh, D, ng, group_size)
    mn = x.amin(-1)
    mx = x.amax(-1)
    max_int = 2 ** bit - 1
    scale = (mx - mn) / max_int
    q = (x - mn.unsqueeze(-1)).div_(scale.unsqueeze(-1) + 1e-7).clamp_(0, max_int).round_().to(torch.int32)
    fpi = 32 // bit
    q = q.view(B, nh, D, T // fpi, fpi)
    code = (q << _shifts(bit, data.device)).sum(-1, dtype=torch.int32)  # disjoint bit fields: sum == bitwise or
    return code, scale, mn


_SHIFTS = {}


def _shifts(bit, dev):
    k = (bit, dev)
    if k not in _SHIFTS:
        _SHIFTS[k] = torch.arange(0, 32, bit, device=dev, dtype=torch.int32)
    return _SHIFTS[k]


class PackedKIVICache(TF5KIVIDynamicCache):
    """TF5KIVIDynamicCache with fake-cache semantics (no km centring, fake sink lengths, fake ThinK masks)."""

    def __init__(self, cache_config) -> None:
        super().__init__(cache_config)
        self.value_sink_len = []

    # ---- update: the base update minus the km centring -------------------------------------------------------------
    def update(self, key_states, value_states, layer_idx, cache_kwargs: Optional[Dict[str, Any]] = None):
        if layer_idx == 0:
            self.is_prefill = (len(self) <= layer_idx)
            self._is_stride = (not self.is_prefill) and (key_states.shape[-2] > 1)
            self._seen_tokens += key_states.shape[-2]
        if self.is_prefill:
            assert len(self) == layer_idx, "PackedKIVICache: layers must be filled in order"
            self._update_prefill(key_states, value_states, layer_idx, cache_kwargs=cache_kwargs)
        elif self._is_stride:
            raise NotImplementedError("PackedKIVICache: multi-token (stride) chunks after prefill are not supported")
        else:
            self._update_generation(key_states, value_states, layer_idx)
        return key_states, value_states

    def _update_prefill(self, key_states, value_states, layer_idx, cache_kwargs=None):
        cfg = self.kivi_config
        R = cfg.residual_length
        gk, bk = cfg.k_group_size[layer_idx], cfg.k_bits[layer_idx]
        gv, bv = cfg.v_group_size[layer_idx], cfg.v_bits[layer_idx]
        T = key_states.shape[-2]
        S = int(getattr(cfg, 'sink', 0) or 0)

        # ThinK keep mask exactly as the fake path's attention forward computes it (uncentred keys, first T - R tokens)
        keep = None
        if getattr(cfg, 'enable_think', False):
            if int(cfg.v_pruning_dim[layer_idx] or 0) > 0:
                raise NotImplementedError("PackedKIVICache: ThinK V-channel pruning is not supported")
            q = None if cache_kwargs is None else cache_kwargs.get('query_states', None)
            pd = int(cfg.k_pruning_dim[layer_idx] or 0)
            old_len = max(0, T - R) if R > 0 else T
            if q is not None and pd > 0 and old_len > 0:
                with torch.no_grad():
                    _, keep = _think_key_pruner_query_driven(key_states[:, :, :old_len, :], q, pruning_dim=pd)

        # K: [sink (round_up(S, gk), FP) | quant | full (T % R)]
        k_end = T - (T % R) if T >= R else 0
        nk = 0
        if S > 0 and k_end > 0:
            nk = min(((S + gk - 1) // gk) * gk, k_end)
        if nk > 0:
            ks = key_states[:, :, :nk, :]
            if keep is not None:
                ks = ks * keep.unsqueeze(2).to(ks.dtype)
            self.key_states_sink_cache.append(ks.contiguous())
        else:
            self.key_states_sink_cache.append(None)
        kq_src = key_states[:, :, nk:k_end, :]
        if kq_src.shape[-2] > 0:
            if keep is not None:
                b, n, L, d = kq_src.shape
                kq_src = kq_src[keep.unsqueeze(2).expand(-1, -1, L, -1)].reshape(b, n, L, -1)
            kq, kscale, kmn = quantize_and_pack_last_dim(kq_src.transpose(2, 3).contiguous(), gk, bk)
        else:
            kq = kscale = kmn = None
        kf = key_states[:, :, k_end:, :].contiguous() if T - k_end > 0 else None

        # V: [sink (S, FP) | quant | full (R)]
        if T <= R:
            vs_, vq, vscale, vmn, vf, nv = None, None, None, None, value_states, 0
        else:
            nv = min(S, T - R) if S > 0 else 0
            vs_ = value_states[:, :, :nv, :].contiguous() if nv > 0 else None
            vq_src = value_states[:, :, nv:T - R, :]
            if vq_src.shape[-2] > 0:
                vq, vscale, vmn = quantize_and_pack_last_dim(vq_src.contiguous(), gv, bv)
            else:
                vq = vscale = vmn = None
            vf = value_states[:, :, T - R:, :].contiguous()
        self.value_states_sink_cache.append(vs_)
        self.value_sink_len.append(nv)

        self.key_states_quant_trans_cache.append(kq)
        self.key_states_full_cache.append(kf)
        self.key_scale_trans_cache.append(kscale)
        self.key_mn_trans_cache.append(kmn)
        self.value_states_quant_cache.append(vq)
        self.value_states_full_cache.append(vf)
        self.value_scale_cache.append(vscale)
        self.value_mn_cache.append(vmn)
        self.key_keep_mask_cache.append(keep)
        self.value_keep_mask_cache.append(None)
        self.km.append(None)

    def lazy_update(self, layer_idx: int):
        cfg = self.kivi_config
        R = cfg.residual_length
        kf = self.key_states_full_cache[layer_idx]
        if kf is not None and kf.shape[-2] == R:
            keep = self.key_keep_mask_cache[layer_idx]
            if keep is not None:
                b, n, L, d = kf.shape
                kf = kf[keep.unsqueeze(2).expand(-1, -1, L, -1)].reshape(b, n, L, -1)
            kq, ks, kmn = quantize_and_pack_last_dim(kf.transpose(2, 3).contiguous(), cfg.k_group_size[layer_idx],
                                                     cfg.k_bits[layer_idx])
            self.key_states_full_cache[layer_idx] = None
            if self.key_states_quant_trans_cache[layer_idx] is not None:
                self.key_states_quant_trans_cache[layer_idx] = torch.cat([self.key_states_quant_trans_cache[layer_idx], kq], 3)
                self.key_scale_trans_cache[layer_idx] = torch.cat([self.key_scale_trans_cache[layer_idx], ks], 3)
                self.key_mn_trans_cache[layer_idx] = torch.cat([self.key_mn_trans_cache[layer_idx], kmn], 3)
            else:
                self.key_states_quant_trans_cache[layer_idx] = kq
                self.key_scale_trans_cache[layer_idx] = ks
                self.key_mn_trans_cache[layer_idx] = kmn
        vfull = self.value_states_full_cache[layer_idx]
        if vfull.shape[-2] > R:
            assert vfull.shape[-2] == R + 1
            vq, vs, vmn = quantize_and_pack_last_dim(vfull[:, :, :1, :].contiguous(), cfg.v_group_size[layer_idx],
                                                     cfg.v_bits[layer_idx])
            self.value_states_full_cache[layer_idx] = vfull[:, :, 1:, :].contiguous()
            if self.value_states_quant_cache[layer_idx] is not None:
                self.value_states_quant_cache[layer_idx] = torch.cat([self.value_states_quant_cache[layer_idx], vq], 2)
                self.value_scale_cache[layer_idx] = torch.cat([self.value_scale_cache[layer_idx], vs], 2)
                self.value_mn_cache[layer_idx] = torch.cat([self.value_mn_cache[layer_idx], vmn], 2)
            else:
                self.value_states_quant_cache[layer_idx] = vq
                self.value_scale_cache[layer_idx] = vs
                self.value_mn_cache[layer_idx] = vmn


def _gqa_mm_logits(qs, k):
    """qs (B, nh, D) fp32 already scaled, k (B, nkv, L, D) -> fp32 (B, nh, L) logits (no repeat_kv copy)."""
    B, nh, D = qs.shape
    nkv = k.shape[1]
    return torch.matmul(qs.view(B, nkv, nh // nkv, D), k.float().transpose(-1, -2)).view(B, nh, -1)


def _gqa_mm_out(p, v):
    B, nh, L = p.shape
    nkv = v.shape[1]
    return torch.matmul(p.reshape(B, nkv, nh // nkv, L), v.float()).view(B, nh, -1)


def packed_decode_forward(module, query_states, key_states, value_states, attention_mask=None, dropout=0.0,
                          scaling=1.0, past_key_value=None, **kwargs):
    """Single-token decode attention on a PackedKIVICache: fp32 logits / softmax / output, packed K and V read by the
    E-0048 kernels. Returns (attn_output (B, 1, nh, D) in the query dtype, None) and runs the cache's lazy_update."""
    cache = past_key_value
    assert isinstance(cache, PackedKIVICache), "packed_decode_forward needs a PackedKIVICache (install(); make_cache())"
    li = module.layer_idx
    cfg = cache.kivi_config
    B, nh, t, D = query_states.shape
    assert t == 1, "packed decode is single-query"
    qf = query_states[:, :, 0, :].float()
    nkv = cache.value_states_full_cache[li].shape[1]
    R = nh // nkv

    parts = []
    ksink = cache.key_states_sink_cache[li]
    kf = cache.key_states_full_cache[li]
    qsc = qf * scaling if (ksink is not None or kf is not None) else None
    if ksink is not None:
        parts.append(_gqa_mm_logits(qsc, ksink))
    kq = cache.key_states_quant_trans_cache[li]
    if kq is not None:
        qs = qf
        keep = cache.key_keep_mask_cache[li]
        if keep is not None:
            km = keep[:, :, None, :].expand(B, nkv, R, D).reshape(B, nh, D)
            qs = qf[km].view(B, nh, -1)
        parts.append(PA.qk_logits(qs, kq, cache.key_scale_trans_cache[li], cache.key_mn_trans_cache[li],
                                  cfg.k_bits[li], cfg.k_group_size[li], scaling))
    if kf is not None:
        parts.append(_gqa_mm_logits(qsc, kf))
    logits = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
    if isinstance(attention_mask, torch.Tensor):
        m = attention_mask[:, :, -1, :] if attention_mask.dim() == 4 else attention_mask[:, None, :]
        if m.dtype == torch.bool:
            m = torch.zeros(m.shape, device=m.device, dtype=torch.float32).masked_fill(~m, float('-inf'))
        logits = logits + m[..., -logits.shape[-1]:].float()
    if STATS is not None:
        STATS.append(logits.abs().amax())
    p = torch.softmax(logits, dim=-1)

    out = None
    o = 0
    vsink = cache.value_states_sink_cache[li]
    if vsink is not None:
        n = vsink.shape[-2]
        out = _gqa_mm_out(p[..., o:o + n], vsink)
        o += n
    vq = cache.value_states_quant_cache[li]
    if vq is not None:
        n = vq.shape[-2]
        y = PA.pv_out(p[..., o:o + n], vq, cache.value_scale_cache[li], cache.value_mn_cache[li], cfg.v_bits[li],
                      cfg.v_group_size[li])
        out = y if out is None else out + y
        o += n
    vf = cache.value_states_full_cache[li]
    y = _gqa_mm_out(p[..., o:], vf)
    assert o + vf.shape[-2] == p.shape[-1], f"layer {li}: V lengths {o}+{vf.shape[-2]} != K length {p.shape[-1]}"
    out = y if out is None else out + y
    attn_output = out.to(query_states.dtype).view(B, nh, 1, D).transpose(1, 2).contiguous()
    cache.lazy_update(li)
    return attn_output, None


def make_cache(config):
    return PackedKIVICache(config.kivi_config)


def install():
    """Route packed decode to packed_decode_forward and make the model wrappers create PackedKIVICache when packing.
    Rebinds names only (model.kivi_utils.forward_for_kivi_gemv, model.tf5.convert.make_kivi_cache)."""
    global ORIG_FORWARD
    import model.kivi_utils as KU
    import model.tf5.convert as CV
    import model.tf5.caches as CC
    if ORIG_FORWARD is None:
        ORIG_FORWARD = KU.forward_for_kivi_gemv
    KU.forward_for_kivi_gemv = packed_decode_forward

    def make_kivi_cache(config):
        kc = config.kivi_config
        return PackedKIVICache(kc) if kc.packing else CC.TF5KIVIFakeCache(kc)
    CV.make_kivi_cache = make_kivi_cache


def uninstall():
    import model.kivi_utils as KU
    import model.tf5.convert as CV
    import model.tf5.caches as CC
    if ORIG_FORWARD is not None:
        KU.forward_for_kivi_gemv = ORIG_FORWARD
    CV.make_kivi_cache = CC.make_kivi_cache
