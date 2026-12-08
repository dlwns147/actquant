"""E-0047: fake quantization for hybrid (linear-attention / SSM + attention) models on transformers 5.x.

New file (E-0047); touches no other file of search_tf5. Works by editing the model's own transformers cache between
forward calls, so the stock modeling code runs unchanged (FP16 parity is exact by construction when every bit is 16).

Per-layer config dict (all keys optional):
  {"w": {<linear name>: bits} | int,       weight RTN (asymmetric, groups of w_group along the input dim), in place
   "w_group": 128,
   "kv": {layer_idx: (k_bits, v_bits)},    KIVI fake quant on full-attention layers: K per-channel (groups of kv_group
   "kv_group": 128, "kv_residual": 128,    tokens), V per-token (groups of kv_group channels), last kv_residual tokens FP
   "state": {layer_idx: bits | [bits per head]},   recurrent-state fake quant (asymmetric RTN), groups of state_group
   "state_group": 128,                     along the KEY dimension (GDN S[dk,dv]: dim -2; Mamba2 h[hd,ds]: ds = dim -1)
   "regime": "writeback" | "snapshot"}     writeback = quantize at the snapshot point and after EVERY later forward
                                           call (stepwise decode = Eq. 3-4 of arXiv:2610.39931); snapshot = once only.
Usage: s = HybridQ(model, cfg); prefill FP with model(...); s.snapshot(cache) at the snapshot point; then s.step(ids,
cache) per token (it calls the model and applies writeback / KIVI after the call).
"""
from __future__ import annotations

import copy
import math

import torch


# ----------------------------------------------------------------------------------------------------------- quantizer
def fq_asym(x: torch.Tensor, bits: int, group: int, dim: int = -1) -> torch.Tensor:
    """Asymmetric min-max round-to-nearest fake quant of x in groups of `group` along `dim` (fp32 math, x's dtype out)."""
    if bits is None or bits >= 16:
        return x
    dt = x.dtype
    xt = x.float().movedim(dim, -1)
    n = xt.shape[-1]
    g = min(group, n)
    assert n % g == 0, (n, g)
    shp = xt.shape
    xg = xt.reshape(*shp[:-1], n // g, g)
    mn = xg.amin(-1, keepdim=True)
    mx = xg.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    scale = ((mx - mn) / qmax).clamp_min(1e-10)
    q = torch.round((xg - mn) / scale).clamp_(0, qmax)
    out = (q * scale + mn).reshape(shp).movedim(-1, dim)
    return out.to(dt)


def fq_state(S: torch.Tensor, bits, group: int, key_dim: int) -> torch.Tensor:
    """S [B, H, a, b]; bits an int or a per-head list. Returns the fake-quantized state (new tensor)."""
    if isinstance(bits, (int, float)) or bits is None:
        return fq_asym(S, bits, group, key_dim)
    bits = list(bits)
    assert len(bits) == S.shape[1], (len(bits), S.shape)
    out = S.clone()
    for b in sorted(set(bits)):
        if b >= 16:
            continue
        idx = torch.tensor([h for h, bb in enumerate(bits) if bb == b], device=S.device)
        out[:, idx] = fq_asym(S[:, idx], b, group, key_dim)
    return out


# ------------------------------------------------------------------------------------------------------- model helpers
def decoder_layers(model):
    """The decoder ModuleList (num_hidden_layers long)."""
    cfg = getattr(model.config, "text_config", None) or model.config
    n = cfg.num_hidden_layers
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == n and "visual" not in name and "mtp" not in name:
            return name, m
    raise RuntimeError("decoder layers not found")


def layer_kinds(model):
    """{layer_idx: 'recurrent' | 'attention' | 'mlp'} from the decoder modules (GDN linear_attn, Mamba2 mixer, attn)."""
    _, layers = decoder_layers(model)
    kinds = {}
    for i, l in enumerate(layers):
        names = {n for n, _ in l.named_children()}
        mixer = getattr(l, "mixer", None)
        if "linear_attn" in names:
            kinds[i] = "recurrent"
        elif "self_attn" in names:
            kinds[i] = "attention"
        elif mixer is not None:
            cn = type(mixer).__name__.lower()
            kinds[i] = "recurrent" if "mamba" in cn else ("attention" if "attention" in cn else "mlp")
        else:
            kinds[i] = "mlp"
    return kinds


def state_key_dim(model) -> int:
    """GDN state [B,H,dk,dv]: key dim -2; Mamba2 [B,H,hd,ds]: key (B/C) dim -1."""
    t = (getattr(model.config, "text_config", None) or model.config).model_type
    return -1 if "nemotron" in t or "mamba" in t or "falcon" in t or "jamba" in t else -2


@torch.no_grad()
def quantize_weights(model, bits, group: int = 128, skip=("lm_head", "embed", "visual", "mtp")):
    """In-place RTN of every nn.Linear in the decoder. bits: int (all) or {name: bits} (missing names stay FP)."""
    lname, layers = decoder_layers(model)
    done = 0
    for name, m in layers.named_modules():
        if not isinstance(m, torch.nn.Linear) or any(s in name for s in skip):
            continue
        full = f"{lname}.{name}"
        b = bits if isinstance(bits, int) else bits.get(full, bits.get(name, 16))
        if b >= 16:
            continue
        W = m.weight.data
        g = group if W.shape[1] % group == 0 else W.shape[1]
        m.weight.data = fq_asym(W, b, g, -1)
        done += 1
    return done


# ----------------------------------------------------------------------------------------------------------- session
class HybridQ:
    def __init__(self, model, cfg: dict | None = None):
        self.model = model
        self.cfg = dict(cfg or {})
        self.kinds = layer_kinds(model)
        self.key_dim = state_key_dim(model)
        self.kv_done: dict = {}
        self.stats: dict = {"state_relerr": {}}

    # state ---------------------------------------------------------------------------------------------------------
    def _state_layers(self, cache):
        for i, lay in enumerate(cache.layers):
            rs = getattr(lay, "recurrent_states", None)
            if rs is not None and rs.get(0) is not None and lay.has_previous_state.get(0, False):
                yield i, lay

    @torch.no_grad()
    def quant_state(self, cache, record: bool = False):
        st = self.cfg.get("state") or {}
        g = self.cfg.get("state_group", 128)
        for i, lay in self._state_layers(cache):
            b = st.get(i, st.get(str(i), 16))
            if b is None or (not isinstance(b, (list, tuple)) and b >= 16) or \
                    (isinstance(b, (list, tuple)) and min(b) >= 16):
                continue
            S = lay.recurrent_states[0]
            Q = fq_state(S, b, g, self.key_dim)
            if record:
                self.stats["state_relerr"][i] = float((Q.float() - S.float()).norm() / S.float().norm().clamp_min(1e-12))
            S.copy_(Q)

    # KIVI -----------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def quant_kv(self, cache):
        kv = self.cfg.get("kv") or {}
        if not kv:
            return
        G = self.cfg.get("kv_group", 128)
        R = self.cfg.get("kv_residual", 128)
        for i, lay in enumerate(cache.layers):
            kb_vb = kv.get(i, kv.get(str(i)))
            if kb_vb is None or getattr(lay, "keys", None) is None or not torch.is_tensor(lay.keys) or lay.keys.numel() == 0:
                continue
            kb, vb = kb_vb
            n = lay.keys.shape[-2]
            target = ((n - R) // G) * G if n > R else 0
            d0 = self.kv_done.get(i, 0)
            if target <= d0:
                continue
            K, V = lay.keys, lay.values  # [B, h, T, d]
            seg = K[:, :, d0:target]  # per-channel: groups of G tokens along T
            K[:, :, d0:target] = fq_asym(seg, kb, G, -2)
            vg = G if V.shape[-1] % G == 0 else V.shape[-1]
            V[:, :, d0:target] = fq_asym(V[:, :, d0:target], vb, vg, -1)
            self.kv_done[i] = target

    # driving ----------------------------------------------------------------------------------------------------------
    def snapshot(self, cache, record: bool = True):
        """Call once at the snapshot point (end of the FP prefill)."""
        self.quant_state(cache, record=record)
        self.quant_kv(cache)

    @torch.no_grad()
    def step(self, ids: torch.Tensor, cache):
        """One forward call (ids [1, n], usually n = 1) on the cache; writeback / KIVI after it. Returns last logits."""
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        if self.cfg.get("regime", "writeback") == "writeback":
            self.quant_state(cache)
        self.quant_kv(cache)
        return out.logits[:, -1].float()

    def fork(self):
        s = HybridQ.__new__(HybridQ)
        s.model, s.cfg, s.kinds, s.key_dim = self.model, self.cfg, self.kinds, self.key_dim
        s.kv_done, s.stats = dict(self.kv_done), copy.deepcopy(self.stats)
        return s


@torch.no_grad()
def prefill(model, ids: torch.Tensor):
    """FP prefill of ids [1, T]; returns (cache, last logits fp32)."""
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    return out.past_key_values, out.logits[:, -1].float()


def clone_cache(cache):
    return copy.deepcopy(cache)
