"""E-0065 KV session: E-0061's KIVI KV quantizer (imported unchanged from experiments/E-0061/code/e61.py: fq_masked,
fq_asym, KV_G = KV_R = 32) on Qwen3.5-2B's 6 full-attention layers, weights BF16, GDN recurrent / conv state untouched.

KIVI (E-0061): K per channel in groups of G=32 tokens (min / max over valid = non-pad positions), V per token in groups of
32 channels, the last R=32 tokens BF16; applied after every forward call to the groups that became complete.

Arms (7; `kv16`, `kv3`, `kv2` = item 1, the others = items 3-4):
  kv16        no KV quantization (FP reference)
  kv3, kv2    KIVI K = V = 3 / 2 bit
  kv2_taylor  kv2 + zero-byte Jensen correction, Taylor form: logit_i -= b_i,
              b_i = sum_c q_c^2 Delta_ic^2 / (24 d)     (Delta_ic = the stored K step of token i's group, channel c)
  kv2_exact   kv2 + exact form: b_i = sum_c log(sinh a_ic / a_ic), a_ic = |q_c| Delta_ic / (2 sqrt d)
  fp_inject   FP K and V (no quantization) + the Taylor bias of the KV2 quantizer ADDED: logit_i += b_i (Delta from the
              KV2 groups computed on the FP keys; keys are not changed)
  rot2        rotation-INT2 comparator: K rotated by the orthonormal Walsh-Hadamard matrix H (d=256), quantized per token
              in groups of 32 rotated channels (2-bit codes + fp16 scale / zero per group of 32 values = KIVI's bytes),
              rotated back (K^ = H^T Q(H K)); V = KIVI 2-bit per token as kv2; same complete-group schedule and R=32
              window. H is parameter-free (0 stored bytes).
Formulas are fixed (no alpha, no scale fitted). q is the post-RoPE query passed to attention; d = head_dim = 256;
sdpa's scale 1/sqrt(d) is the model's (Qwen3_5Attention.scaling). Residual-window tokens (BF16) have Delta = 0, b = 0.
Within a group Delta_ic does not depend on i, so b_i is constant inside a group (stored per group: [B, Hkv, n_groups, d]).
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/SSD/actquant_rloop/work/rloop/experiments/E-0061/code")
from e61 import KV_G, KV_R, fq_asym, fq_masked  # noqa: E402

ARMS = ("kv16", "kv3", "kv2", "kv2_taylor", "kv2_exact", "fp_inject", "rot2")
BITS = {"kv16": 16, "kv3": 3, "kv2": 2, "kv2_taylor": 2, "kv2_exact": 2, "fp_inject": 2, "rot2": 2}
BIAS = {"kv2_taylor": -1, "kv2_exact": -1, "fp_inject": +1}       # sign applied to b
FORM = {"kv2_taylor": "taylor", "kv2_exact": "exact", "fp_inject": "taylor"}


# ------------------------------------------------------------------------------------------------ closed forms
def log_sinhc(a):
    """log(sinh(a)/a) for a >= 0, float64-stable: series below 1e-2, a - log(2a) + log1p(-exp(-2a)) otherwise."""
    a = a.abs()
    small = a < 1e-2
    a2 = a * a
    ser = a2 / 6 - a2 * a2 / 180
    big = a - torch.log(2 * a.clamp_min(1e-30)) + torch.log1p(-torch.exp(-2 * a))
    return torch.where(small, ser, big)


def bias_groups(q, dg, form):
    """q [B, Hq, Lq, d] (any float), dg [B, Hkv, n, d] step per group / channel -> b [B, Hq, Lq, n] float32."""
    B, Hq, Lq, d = q.shape
    rep = Hq // dg.shape[1]
    dg = dg.float().repeat_interleave(rep, dim=1)               # [B, Hq, n, d]
    qf = q.float()
    if form == "taylor":
        return torch.matmul(qf * qf, (dg * dg).transpose(-1, -2)) / (24.0 * d)
    out = []
    for j in range(Lq):                                          # Lq is 1 in decode
        a = qf[:, :, j, None, :].abs() * dg / (2.0 * math.sqrt(d))   # [B, Hq, n, d]
        out.append(log_sinhc(a).sum(-1))
    return torch.stack(out, 2)


# ------------------------------------------------------------------------------------------------ quantizers
def k_step(x, bits, valid=None):
    """KIVI K step per (channel, 32-token group): x [B, h, T, d] with T % 32 == 0 -> [B, h, T/32, d] (fp32), same
    min / max (valid positions only) as e61.fq_masked."""
    B, h, T, d = x.shape
    xg = x.float().reshape(B, h, T // KV_G, KV_G, d)
    if valid is None:
        mn, mx = xg.amin(3), xg.amax(3)
    else:
        vg = valid.expand(B, h, T, 1).reshape(B, h, T // KV_G, KV_G, 1)
        mn = torch.where(vg, xg, torch.full_like(xg, float("inf"))).amin(3)
        mx = torch.where(vg, xg, torch.full_like(xg, float("-inf"))).amax(3)
        empty = ~vg.any(3)
        mn = torch.where(empty, torch.zeros_like(mn), mn)
        mx = torch.where(empty, torch.zeros_like(mx), mx)
    return ((mx - mn) / (2 ** bits - 1)).clamp_min(1e-10)


def hadamard(d, device):
    H = torch.ones(1, 1, device=device)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(d)


def rot_quant(K, bits, H):
    """QuaRot-style: K^ = Q(K H^T) H with per-token groups of 32 rotated channels (asym min-max RTN)."""
    R = K.float() @ H.T
    return (fq_asym(R, bits, 32, -1).float() @ H).to(K.dtype)


# ------------------------------------------------------------------------------------------------ session
class Sess65:
    def __init__(self, arm, att_layers):
        assert arm in ARMS, arm
        self.arm = arm
        self.bits = BITS[arm]
        self.att = list(att_layers)
        self.done = {}
        self.dg = {}          # layer -> [B, Hkv, n_groups, d] K step of every quantized group (bias arms)
        self.H = None
        self.qtok = 0

    @torch.no_grad()
    def after_forward(self, cache, valid=None):
        if self.arm == "kv16":
            return
        for i in self.att:
            lay = cache.layers[i]
            K, V = lay.keys, lay.values
            n = K.shape[-2]
            target = ((n - KV_R) // KV_G) * KV_G if n > KV_R else 0
            d0 = self.done.get(i, 0)
            if target <= d0:
                continue
            vm = None if valid is None else valid[:, None, d0:target, None]
            if self.arm in BIAS:
                st = k_step(K[:, :, d0:target], self.bits, vm)
                self.dg[i] = st if i not in self.dg else torch.cat([self.dg[i], st], 2)
            if self.arm == "rot2":
                if self.H is None:
                    self.H = hadamard(K.shape[-1], K.device)
                K[:, :, d0:target] = rot_quant(K[:, :, d0:target], self.bits, self.H)
                V[:, :, d0:target] = fq_asym(V[:, :, d0:target], self.bits, KV_G, -1)
            elif self.arm != "fp_inject":
                K[:, :, d0:target] = fq_masked(K[:, :, d0:target], self.bits, KV_G, -2, vm)
                V[:, :, d0:target] = fq_asym(V[:, :, d0:target], self.bits, KV_G, -1)
            self.done[i] = target
            if i == self.att[0]:
                self.qtok += target - d0

    def bias_full(self, layer, q, T):
        """[B, Hq, Lq, T] float32 additive logit term (sign included), or None when nothing is quantized."""
        if self.arm not in BIAS or layer not in self.dg:
            return None
        bg = bias_groups(q, self.dg[layer], FORM[self.arm]) * BIAS[self.arm]     # [B, Hq, Lq, n]
        bt = bg.repeat_interleave(KV_G, dim=-1)
        pad = T - bt.shape[-1]
        return F.pad(bt, (0, pad)) if pad > 0 else bt


# ------------------------------------------------------------------------------------------------ attention hook
CURRENT = {"sess": None, "capture": None}


def biased_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    """sdpa with an additive per-(query, key) logit term: softmax(q k^T * scaling + mask + bias) v. Used only by the
    bias arms when the layer has quantized groups; every other call goes to transformers' own sdpa unchanged."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    sess = CURRENT["sess"]
    cap = CURRENT["capture"]
    li = getattr(module, "layer_idx", None)
    if cap is not None:
        cap[li] = (query.detach(), key.detach())
    bias = None if sess is None else sess.bias_full(li, query, key.shape[-2])
    if bias is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                      is_causal=is_causal, **kw)
    B, Hq, Lq, d = query.shape
    T = key.shape[-2]
    rep = Hq // key.shape[1]
    k = key.repeat_interleave(rep, 1)
    v = value.repeat_interleave(rep, 1)
    if attention_mask is None:
        m = torch.ones(Lq, T, dtype=torch.bool, device=query.device).tril(T - Lq)[None, None]
    else:
        m = attention_mask
    if m.dtype == torch.bool:
        mf = torch.zeros(m.shape, dtype=torch.float32, device=query.device).masked_fill(~m, float("-inf"))
    else:
        mf = m.float()
    am = (mf + bias).to(query.dtype)
    out = F.scaled_dot_product_attention(query, k, v, attn_mask=am, dropout_p=0.0, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def install():
    from transformers import AttentionInterface
    AttentionInterface.register("sdpa", biased_sdpa)
