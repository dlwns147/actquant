"""E-0051: E-0048's packed KIVI decode (search_tf5 model/tf5/kivi_packed.py, unchanged) extended in this NEW file with the
three things the prereg's configurations need and E-0048's PackedKIVICache refuses or lacks:

1. 3-bit (D-038): quantised with max_int = 7 (fake_quant's 3-bit arithmetic: scale = (mx - mn) / 7, codes 0..7) and
   packed with HQQ's pack_3bit_32 layout (10 codes / int32) along the head dim, for K (per-channel groups) and V
   (per-token groups) alike: codes (B, nkv, T, 13) int32 (D = 128, 3.25 bits / code), read by code/csrc/packed3.cu
   (code/packed3.py). K and V scale / min layouts are E-0048's. 2 / 4-bit stay on E-0048's kernels unchanged.
2. ThinK V-channel pruning: the fake cache zero-fills the pruned V channels before AND after fake_quant (KIVICache.py,
   ThinK Appendix D). Here: V (sink and quantised part) is zeroed by the keep mask before quantising, and the decode
   output of the sink / quantised part is multiplied by the mask (p @ (deq * m) = (p @ deq) * m). The mask is computed
   as the fake attention forward does (_think_value_pruner_attention_driven(V_old, q, K_old) on the first T - R tokens).
3. Hadamard KV rotation (model/kv_rotation.py, rebinds fake_quant to x -> fq(x @ H) @ H^T): the packed codes are those of
   (masked K) @ H / (masked V) @ H, computed with the same basis() in the same dtype; decode uses q' = (q * keep_k) @ H
   (fp32) against the rotated codes of the PREFILL-quantised keys and q' = q @ H against keys quantised later by a
   residual flush (the fake's lazy_update masks K before fake_quant but, unlike its prefill / stride paths, not after,
   so with rotation its flushed keys keep the non-zero pruned channels of fq(K_m H) H^T; exec_4 fix of unit check C), and (p @ deq(V H)) @ H^T * keep_v. K channels are then zero-masked, not gathered
   (with rotation the pruned channels of deq @ H^T are not zero before the mask). Layers flagged plain by
   set_layer_rotation are not rotated.
4. Multi-token chunks after prefill (exec_9, launch_3 issue 1: the project's J pushes the last 512 tokens in stride-128
   chunks): PackedCacheX.update / _update_stride follow TF5KIVIFakeCache._update_stride; the chunk attends with the
   standard sdpa over [sink | dequantised packed part | FP part] (the packed decode kernel serves single-token steps
   only). Stride-quantised keys are masked after quantisation (k_pre_len grows), as in the fake stride path.
Everything else (sink lengths, residual flush, fp32 logits / softmax / PV, no km centring) is E-0048's.
install() rebinds model.kivi_utils.forward_for_kivi_gemv and model.tf5.convert.make_kivi_cache (as E-0048's install())."""
from typing import Any, Dict, Optional

import torch

from model.KIVICache import _think_key_pruner_query_driven, _think_value_pruner_attention_driven
import model.tf5.kivi_packed as KP
from quant.kivi_utils import packed_attn as PA
import packed3 as P3

STORE = {2: 2, 4: 4, 8: 8}  # code bits -> E-0048 storage bits (3-bit: packed3, HQQ layout)


def _rot():
    try:
        import model.kv_rotation as KR
    except Exception:  # noqa: BLE001
        return None
    return KR if KR.is_enabled() else None


def rotates(kind, layer_idx):
    """kind 'k' (scheme channel) / 'v' (scheme token): True when fake_quant of this tensor in this layer is rotated."""
    KR = _rot()
    if KR is None:
        return False
    st = KR._STATE
    along = st['k_scheme'] if kind == 'k' else st['v_scheme']
    if not KR._rotates(along):
        return False
    return layer_idx not in (st.get('plain') or {}).get(kind, ())


def H(D, device, dtype):
    import model.kv_rotation as KR
    return KR.basis(D, device, dtype)


def quant_codes(data: torch.Tensor, group_size: int, bit: int):
    """fake_quant's arithmetic on groups of group_size along the last dim -> int32 codes (same shape), scale, mn."""
    sh = data.shape
    assert sh[-1] % group_size == 0
    x = data.reshape(*sh[:-1], sh[-1] // group_size, group_size)
    mn = x.amin(-1)
    mx = x.amax(-1)
    max_int = 2 ** bit - 1
    scale = (mx - mn) / max_int
    q = (x - mn.unsqueeze(-1)).div_(scale.unsqueeze(-1) + 1e-7).clamp_(0, max_int).round_().to(torch.int32)
    return q.view(sh), scale, mn


def quantize_and_pack(data: torch.Tensor, group_size: int, bit: int, kind: str):
    """kind 'k': data (B, nh, D, T) (groups along T); kind 'v': data (B, nh, T, D) (groups along D).
    2 / 4 / 8 bit: E-0048's layout (packed along the last dim). 3 bit: HQQ 3-bit words along D -> (B, nh, T, W)."""
    assert data.dim() == 4
    q, scale, mn = quant_codes(data, group_size, bit)
    if bit == 3:
        return P3.pack3(q.transpose(2, 3) if kind == 'k' else q).contiguous(), scale, mn
    sb = STORE[bit]
    B, nh, D, T = q.shape
    fpi = 32 // sb
    q = q.view(B, nh, D, T // fpi, fpi)
    code = (q << KP._shifts(sb, data.device)).sum(-1, dtype=torch.int32)
    return code, scale, mn


def kq_len_dim(bit):
    """dim of the packed K tensor along which tokens grow (E-0048: 3, codes (B, nkv, D, T/pf); 3-bit: 2)."""
    return 2 if bit == 3 else 3


def unpack_codes(code, bit, kind, D):
    """Inverse of quantize_and_pack's packing -> int32 codes in the quantisation layout (k: (B, nh, D, T); v: (B, nh, T, D))."""
    if bit == 3:
        c = P3.unpack3(code, D)
        return c.transpose(2, 3) if kind == 'k' else c
    sb = STORE[bit]
    fpi = 32 // sb
    B, nh, X, W = code.shape
    sh = KP._shifts(sb, code.device)
    return ((code.unsqueeze(-1) >> sh) & (2 ** sb - 1)).reshape(B, nh, X, W * fpi)


def unpack_dequant(code, scale, mn, group_size, bit, kind, D):
    """-> dequantised (k: (B, nh, D, T); v: (B, nh, T, D)) in mn's dtype with the kernels' arithmetic bf16(bf16(code * scale) + mn)."""
    return P3.deq(unpack_codes(code, bit, kind, D), scale, mn, group_size)


class PackedCacheX(KP.PackedKIVICache):
    """E-0048's PackedKIVICache + 3-bit storage, V pruning and KV rotation (see module doc)."""

    def __init__(self, cache_config) -> None:
        super().__init__(cache_config)
        self.rot_k = []
        self.rot_v = []
        self.k_pre_len = []  # K tokens quantised at prefill (their pruned channels are masked after quantisation)

    # K / V pre-quantisation transforms ------------------------------------------------------------------------------
    def _k_src(self, k, li):  # k (B, nkv, L, D) -> masked (and rotated) in k's dtype
        keep = self.key_keep_mask_cache[li] if li < len(self.key_keep_mask_cache) else None
        if keep is not None:
            k = k * keep.unsqueeze(2).to(k.dtype)
        if self.rot_k[li]:
            k = k @ H(k.shape[-1], k.device, k.dtype)
        return k

    def _v_src(self, v, li):
        vkeep = self.value_keep_mask_cache[li] if li < len(self.value_keep_mask_cache) else None
        if vkeep is not None:
            v = v * vkeep.unsqueeze(2).to(v.dtype)
        if self.rot_v[li]:
            v = v @ H(v.shape[-1], v.device, v.dtype)
        return v

    def _update_prefill(self, key_states, value_states, layer_idx, cache_kwargs=None):
        cfg = self.kivi_config
        li = layer_idx
        R = cfg.residual_length
        gk, bk = cfg.k_group_size[li], cfg.k_bits[li]
        gv, bv = cfg.v_group_size[li], cfg.v_bits[li]
        T = key_states.shape[-2]
        S = int(getattr(cfg, 'sink', 0) or 0)
        self.rot_k.append(rotates('k', li))
        self.rot_v.append(rotates('v', li))

        keep = vkeep = None
        if getattr(cfg, 'enable_think', False):
            q = None if cache_kwargs is None else cache_kwargs.get('query_states', None)
            pd = int(cfg.k_pruning_dim[li] or 0)
            vpd = int(cfg.v_pruning_dim[li] or 0)
            old_len = max(0, T - R) if R > 0 else T
            if q is not None and old_len > 0:
                with torch.no_grad():
                    if pd > 0:
                        _, keep = _think_key_pruner_query_driven(key_states[:, :, :old_len, :], q, pruning_dim=pd)
                    if vpd > 0:
                        _, vkeep = _think_value_pruner_attention_driven(value_states[:, :, :old_len, :], q,
                                                                        key_states[:, :, :old_len, :], pruning_dim=vpd)
        self.key_keep_mask_cache.append(keep)
        self.value_keep_mask_cache.append(vkeep)

        # K: [sink (round_up(S, gk), FP, masked) | quant | full (T % R)]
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
            kq, kscale, kmn = quantize_and_pack(self._k_src(kq_src, li).transpose(2, 3).contiguous(), gk, bk, 'k')
        else:
            kq = kscale = kmn = None
        kf = key_states[:, :, k_end:, :].contiguous() if T - k_end > 0 else None
        self.k_pre_len.append(int(kq_src.shape[-2]) if kq is not None else 0)

        # V: [sink (S, FP, masked) | quant | full (R)]
        if T <= R:
            vs_, vq, vscale, vmn, vf, nv = None, None, None, None, value_states, 0
        else:
            nv = min(S, T - R) if S > 0 else 0
            if nv > 0:
                vs_ = value_states[:, :, :nv, :]
                if vkeep is not None:
                    vs_ = vs_ * vkeep.unsqueeze(2).to(vs_.dtype)
                vs_ = vs_.contiguous()
            else:
                vs_ = None
            vq_src = value_states[:, :, nv:T - R, :]
            if vq_src.shape[-2] > 0:
                vq, vscale, vmn = quantize_and_pack(self._v_src(vq_src, li).contiguous(), gv, bv, 'v')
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
        self.km.append(None)

    # stride chunks (exec_9, launch_3 issue 1) -------------------------------------------------------------------------
    def update(self, key_states, value_states, layer_idx, cache_kwargs: Optional[Dict[str, Any]] = None):
        """E-0048's update (prefill / single-token decode) + multi-token chunks after prefill, which E-0048 refuses.
        A chunk follows TF5KIVIFakeCache._update_stride (KV_STRIDE_KEEP=1, the default): the chunk's own keys stay FP,
        the old FP residual keys are quantised in whole multiples of R, values keep the last R tokens FP. Its attention
        is the standard sdpa over the returned K / V (kivi_utils.attention_forward, stride branch), here [sink |
        dequantised (unpacked, un-rotated, masked) quant part | FP part] -- the same layout the fake cache returns."""
        if not (len(self) > layer_idx and key_states.shape[-2] > 1):
            return super().update(key_states, value_states, layer_idx, cache_kwargs)
        if layer_idx == 0:
            self.is_prefill = False
            self._is_stride = True
            self._seen_tokens += key_states.shape[-2]
            self.n_stride_updates = getattr(self, 'n_stride_updates', 0) + 1
        return self._update_stride(key_states, value_states, layer_idx)

    def _quant_k_len(self, li):
        mn = self.key_mn_trans_cache[li]
        return 0 if mn is None else int(mn.shape[3]) * self.kivi_config.k_group_size[li]

    def _update_stride(self, key_states, value_states, li):
        import os
        cfg = self.kivi_config
        R = cfg.residual_length
        S = int(getattr(cfg, 'sink', 0) or 0)
        if os.environ.get('KV_STRIDE_KEEP', '1') != '1':
            raise NotImplementedError('PackedCacheX stride: only the KV_STRIDE_KEEP=1 path (the fake default) is implemented')
        # every quantised key so far must come from prefill / stride (masked after quantisation in the fake); keys
        # flushed by a single-token decode (lazy_update, not masked after) before a chunk are not supported
        if self._quant_k_len(li) != self.k_pre_len[li]:
            raise NotImplementedError(f'layer {li}: stride chunk after decode-flushed keys '
                                      f'({self._quant_k_len(li)} quantised, {self.k_pre_len[li]} from prefill / stride)')
        # K
        kf = self.key_states_full_cache[li]
        ck = torch.cat([kf, key_states], 2) if kf is not None else key_states
        n_old = ck.shape[2] - key_states.shape[2]
        n_q = n_old - n_old % R
        if n_q > 0:
            if S > 0 and self.key_states_sink_cache[li] is None and self.key_states_quant_trans_cache[li] is None:
                raise NotImplementedError(f'layer {li}: sink tokens first quantised in a stride chunk')
            gk, bk = cfg.k_group_size[li], cfg.k_bits[li]
            assert n_q % gk == 0, (n_q, gk)
            kq, ks, kmn = quantize_and_pack(self._k_src(ck[:, :, :n_q, :], li).transpose(2, 3).contiguous(), gk, bk, 'k')
            if self.key_states_quant_trans_cache[li] is not None:
                self.key_states_quant_trans_cache[li] = torch.cat([self.key_states_quant_trans_cache[li], kq], kq_len_dim(bk))
                self.key_scale_trans_cache[li] = torch.cat([self.key_scale_trans_cache[li], ks], 3)
                self.key_mn_trans_cache[li] = torch.cat([self.key_mn_trans_cache[li], kmn], 3)
            else:
                self.key_states_quant_trans_cache[li], self.key_scale_trans_cache[li], self.key_mn_trans_cache[li] = kq, ks, kmn
            self.k_pre_len[li] += n_q  # masked after quantisation, as the fake's _update_stride does
        new_kf = ck[:, :, n_q:, :].contiguous()
        self.key_states_full_cache[li] = new_kf
        # V
        cv = torch.cat([self.value_states_full_cache[li], value_states], 2)
        if cv.shape[2] > R:
            if S > 0 and self.value_states_sink_cache[li] is None and self.value_states_quant_cache[li] is None:
                raise NotImplementedError(f'layer {li}: V sink tokens first quantised in a stride chunk')
            gv, bv = cfg.v_group_size[li], cfg.v_bits[li]
            vq, vs, vmn = quantize_and_pack(self._v_src(cv[:, :, :-R, :], li).contiguous(), gv, bv, 'v')
            if self.value_states_quant_cache[li] is not None:
                self.value_states_quant_cache[li] = torch.cat([self.value_states_quant_cache[li], vq], 2)
                self.value_scale_cache[li] = torch.cat([self.value_scale_cache[li], vs], 2)
                self.value_mn_cache[li] = torch.cat([self.value_mn_cache[li], vmn], 2)
            else:
                self.value_states_quant_cache[li], self.value_scale_cache[li], self.value_mn_cache[li] = vq, vs, vmn
            cv = cv[:, :, -R:, :]
        new_vf = cv.contiguous()
        self.value_states_full_cache[li] = new_vf
        Kd, Vd = self.dequant_kv(li)
        dt = key_states.dtype
        K = new_kf if Kd is None else torch.cat([Kd.to(dt), new_kf], 2)
        V = new_vf if Vd is None else torch.cat([Vd.to(dt), new_vf], 2)
        return K, V

    def lazy_update(self, layer_idx: int):
        cfg = self.kivi_config
        li = layer_idx
        R = cfg.residual_length
        kf = self.key_states_full_cache[li]
        if kf is not None and kf.shape[-2] == R:
            kq, ks, kmn = quantize_and_pack(self._k_src(kf, li).transpose(2, 3).contiguous(), cfg.k_group_size[li],
                                            cfg.k_bits[li], 'k')
            self.key_states_full_cache[li] = None
            if self.key_states_quant_trans_cache[li] is not None:
                self.key_states_quant_trans_cache[li] = torch.cat([self.key_states_quant_trans_cache[li], kq], kq_len_dim(cfg.k_bits[li]))
                self.key_scale_trans_cache[li] = torch.cat([self.key_scale_trans_cache[li], ks], 3)
                self.key_mn_trans_cache[li] = torch.cat([self.key_mn_trans_cache[li], kmn], 3)
            else:
                self.key_states_quant_trans_cache[li] = kq
                self.key_scale_trans_cache[li] = ks
                self.key_mn_trans_cache[li] = kmn
        vfull = self.value_states_full_cache[li]
        if vfull.shape[-2] > R:
            assert vfull.shape[-2] == R + 1
            vq, vs, vmn = quantize_and_pack(self._v_src(vfull[:, :, :1, :], li).contiguous(), cfg.v_group_size[li],
                                            cfg.v_bits[li], 'v')
            self.value_states_full_cache[li] = vfull[:, :, 1:, :].contiguous()
            if self.value_states_quant_cache[li] is not None:
                self.value_states_quant_cache[li] = torch.cat([self.value_states_quant_cache[li], vq], 2)
                self.value_scale_cache[li] = torch.cat([self.value_scale_cache[li], vs], 2)
                self.value_mn_cache[li] = torch.cat([self.value_mn_cache[li], vmn], 2)
            else:
                self.value_states_quant_cache[li] = vq
                self.value_scale_cache[li] = vs
                self.value_mn_cache[li] = vmn

    # sanity: the K / V the decode reads, in the fake cache's layout ------------------------------------------------
    def dequant_kv(self, li):
        """(K, V) = [sink | dequantised quant part] (B, nkv, T, D) as the decode sees them (unrotated, masked), in the
        cache dtype: comparable with TF5KIVIFakeCache.key_states_quant_trans_cache / value_states_quant_cache."""
        cfg = self.kivi_config
        out = []
        kparts = []
        if self.key_states_sink_cache[li] is not None:
            kparts.append(self.key_states_sink_cache[li])
        kq = self.key_states_quant_trans_cache[li]
        if kq is not None:
            mn = self.key_mn_trans_cache[li]
            k = unpack_dequant(kq, self.key_scale_trans_cache[li], mn, cfg.k_group_size[li], cfg.k_bits[li], 'k',
                               mn.shape[2]).transpose(2, 3)
            if self.rot_k[li]:
                k = k @ H(k.shape[-1], k.device, k.dtype).T
            keep = self.key_keep_mask_cache[li]
            if keep is not None:
                n0 = self.k_pre_len[li] if self.rot_k[li] else k.shape[2]
                k = torch.cat([k[:, :, :n0] * keep.unsqueeze(2).to(k.dtype), k[:, :, n0:]], 2)
            kparts.append(k)
        out.append(torch.cat(kparts, 2) if kparts else None)
        vparts = []
        if self.value_states_sink_cache[li] is not None:
            vparts.append(self.value_states_sink_cache[li])
        vq = self.value_states_quant_cache[li]
        if vq is not None:
            mn = self.value_mn_cache[li]
            v = unpack_dequant(vq, self.value_scale_cache[li], mn, cfg.v_group_size[li], cfg.v_bits[li], 'v',
                               mn.shape[-1] * cfg.v_group_size[li])
            if self.rot_v[li]:
                v = v @ H(v.shape[-1], v.device, v.dtype).T
            vkeep = self.value_keep_mask_cache[li]
            if vkeep is not None:
                v = v * vkeep.unsqueeze(2).to(v.dtype)
            vparts.append(v)
        out.append(torch.cat(vparts, 2) if vparts else None)
        return out


def decode_forward(module, query_states, key_states, value_states, attention_mask=None, dropout=0.0, scaling=1.0,
                   past_key_value=None, **kwargs):
    """KP.packed_decode_forward with masked / rotated q for the packed K, and masked / un-rotated packed-V output."""
    cache = past_key_value
    assert isinstance(cache, PackedCacheX), "decode_forward needs a PackedCacheX (install())"
    li = module.layer_idx
    cfg = cache.kivi_config
    B, nh, t, D = query_states.shape
    assert t == 1, "packed decode is single-query"
    qf = query_states[:, :, 0, :].float()
    nkv = cache.value_states_full_cache[li].shape[1]
    G = nh // nkv

    parts = []
    ksink = cache.key_states_sink_cache[li]
    kf = cache.key_states_full_cache[li]
    qsc = qf * scaling if (ksink is not None or kf is not None) else None
    if ksink is not None:
        parts.append(KP._gqa_mm_logits(qsc, ksink))
    kq = cache.key_states_quant_trans_cache[li]
    if kq is not None:
        kb, kg = cfg.k_bits[li], cfg.k_group_size[li]
        ksc, kmn = cache.key_scale_trans_cache[li], cache.key_mn_trans_cache[li]

        def qk(qv, kq_, ks_, km_):
            if kb == 3:
                return P3.qk_logits(qv, kq_, ks_, km_, kg, scaling)
            return PA.qk_logits(qv, kq_, ks_, km_, STORE[kb], kg, scaling)
        qs = qf
        keep = cache.key_keep_mask_cache[li]
        if keep is not None:
            qs = qs * keep[:, :, None, :].expand(B, nkv, G, D).reshape(B, nh, D).float()
        if cache.rot_k[li]:
            Hm = H(D, qs.device, torch.float32)
            qs = qs @ Hm
        lg = qk(qs, kq, ksc, kmn)
        n0 = cache.k_pre_len[li]
        if keep is not None and cache.rot_k[li] and lg.shape[-1] > n0:
            # keys flushed after prefill: the fake keeps their pruned channels (no mask after fake_quant) -> unmasked q
            assert n0 % kg == 0
            if kb == 3:
                kq2 = kq[:, :, n0:]
            else:
                fpi = 32 // STORE[kb]
                assert n0 % fpi == 0
                kq2 = kq[..., n0 // fpi:]
            lg2 = qk(qf @ Hm, kq2.contiguous(), ksc[..., n0 // kg:].contiguous(), kmn[..., n0 // kg:].contiguous())
            lg = torch.cat([lg[..., :n0], lg2], -1)
        parts.append(lg)
    if kf is not None:
        parts.append(KP._gqa_mm_logits(qsc, kf))
    logits = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
    if isinstance(attention_mask, torch.Tensor):
        m = attention_mask[:, :, -1, :] if attention_mask.dim() == 4 else attention_mask[:, None, :]
        if m.dtype == torch.bool:
            m = torch.zeros(m.shape, device=m.device, dtype=torch.float32).masked_fill(~m, float('-inf'))
        logits = logits + m[..., -logits.shape[-1]:].float()
    p = torch.softmax(logits, dim=-1)

    out = None
    o = 0
    vsink = cache.value_states_sink_cache[li]
    if vsink is not None:
        n = vsink.shape[-2]
        out = KP._gqa_mm_out(p[..., o:o + n], vsink)
        o += n
    vq = cache.value_states_quant_cache[li]
    if vq is not None:
        n = vq.shape[-2]
        if cfg.v_bits[li] == 3:
            y = P3.pv_out(p[..., o:o + n], vq, cache.value_scale_cache[li], cache.value_mn_cache[li], cfg.v_group_size[li])
        else:
            y = PA.pv_out(p[..., o:o + n], vq, cache.value_scale_cache[li], cache.value_mn_cache[li],
                          STORE[cfg.v_bits[li]], cfg.v_group_size[li])
        if cache.rot_v[li]:
            y = y @ H(D, y.device, torch.float32).T
        vkeep = cache.value_keep_mask_cache[li]
        if vkeep is not None:
            y = y * vkeep[:, :, None, :].expand(B, nkv, G, D).reshape(B, nh, D).float()
        out = y if out is None else out + y
        o += n
    vf = cache.value_states_full_cache[li]
    y = KP._gqa_mm_out(p[..., o:], vf)
    assert o + vf.shape[-2] == p.shape[-1], f"layer {li}: V lengths {o}+{vf.shape[-2]} != K length {p.shape[-1]}"
    out = y if out is None else out + y
    attn_output = out.to(query_states.dtype).view(B, nh, 1, D).transpose(1, 2).contiguous()
    cache.lazy_update(li)
    return attn_output, None


def install():
    import model.kivi_utils as KU
    import model.tf5.convert as CV
    import model.tf5.caches as CC
    KP.install()  # records the original forward once
    KU.forward_for_kivi_gemv = decode_forward

    def make_kivi_cache(config):
        kc = config.kivi_config
        return PackedCacheX(kc) if kc.packing else CC.TF5KIVIFakeCache(kc)
    CV.make_kivi_cache = make_kivi_cache
