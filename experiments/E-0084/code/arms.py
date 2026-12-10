"""E-0064 (copied from E-0063; change: Weyl phase from a counter hash, no table) state-rounding arms on Qwen3.5 GatedDeltaNet recurrent states (state only; W and KV stay BF16).

Store point: transformers' LinearAttentionLayer.update_recurrent_state (the same hook E-0054 / HybridQuant uses: the
prefill's final state and every decoded token's state are stored, the next step reads the stored state).
Grid: HybridQuant's asymmetric uniform grid, one (fp32 scale, integer zero) per 128 values along d_v
(hybridquant.quant._rtn arithmetic). Arms:
  fp        no rounding (sanity reference)
  rtn8      round-to-nearest 8 bit (== hybridquant fake_quant int8g128; checked in sanity.py)
  weyl8     8 bit, non-subtractive dither u = frac(phi_e + t * alpha) (Weyl low-discrepancy sequence over the store
            index t; phi_e = frac(e * (sqrt2 - 1)) for the element index e within [H, d_k, d_v]); q = floor(x/s + u).
            u is a function of (t, e) only: zero extra bytes. E[q*s] = x over uniform u (unbiased).
            E-0064 (prereg code change iv): phase_mode="hash" (default) recomputes phi_e at every store from the
            element counter e = (head * d_k + row) * d_v + col (layer and step enter only through t; E-0063's phase
            did not depend on the layer, so neither does this) with the same float64 Weyl map; nothing persists
            between stores. phase_mode="table" is E-0063's cached-table version, kept only for the identity check.
  ef8       error feedback: store Q8(S + r), r = fp16((S + r) - Q8(S + r))  (8-bit codes + 16-bit residual)
  ef62      error feedback with a 2-bit residual: store Q6(S + r), r = s * (c - 1.5) / 4,
            c = clamp(round(4 e / s + 1.5), 0, 3), e = (S + r) - Q6(S + r) (residual levels +-1/8, +-3/8 of the
            group's own step s: no extra scale) -> 6 + 2 bits
  weyl644   Weyl dither, 6 bit, with the heads listed in ``hi_heads`` (per layer) at 7 bit (mixed 6/7 at PACE's bytes)
  pace48    PACE-4/8 (StateQuant implementation, E-0054's published cell: int8 k/v decode buffer) -> statequant.apply
Residual / store counters reset at the prefill store (as HybridQuant).
``measure_at``: at that store index every layer's stored state is packed into real byte tensors (bit-packed codes,
scales, zeros, residual codes), unpacked, checked equal to the fake-quantized state, and the byte counts recorded.
"""
from __future__ import annotations

import contextlib
import math

import torch
from transformers import cache_utils

ALPHA = (math.sqrt(5.0) - 1.0) / 2.0
ALPHA2 = math.sqrt(2.0) - 1.0
G = 128
ARMS = ("fp", "rtn8", "weyl8", "ef8", "ef62", "weyl644", "pace48")


def grid(xf, bits):
    """xf [n, g] fp32; bits int or [n, 1] tensor. Returns scale, zero, qmax (HybridQuant _rtn arithmetic)."""
    qmax = (2 ** bits - 1) if isinstance(bits, int) else (torch.pow(2.0, bits.float()) - 1)
    mn = xf.amin(dim=-1, keepdim=True)
    mx = xf.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / qmax).clamp_min(1e-8)
    zero = torch.round(-mn / scale)
    return scale, zero, qmax


def quant(xf, bits, u=None):
    scale, zero, qmax = grid(xf, bits)
    y = xf / scale
    r = torch.round(y) if u is None else torch.floor(y + u)
    q = torch.minimum((r + zero).clamp_(min=0), torch.as_tensor(qmax, device=xf.device, dtype=xf.dtype)
                      if isinstance(qmax, int) else qmax)
    return q, scale, zero


def deq(q, scale, zero):
    return (q - zero) * scale


# ---------------- packing (measured bytes)
def bitpack(q, b):
    """q: integer-valued tensor in [0, 2^b); returns uint8 tensor of ceil(N*b/8) bytes."""
    v = q.reshape(-1).to(torch.int32)
    n = v.numel()
    bits = ((v[:, None] >> torch.arange(b, device=v.device, dtype=torch.int32)) & 1).reshape(-1)
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat([bits, bits.new_zeros(pad)])
    w = (1 << torch.arange(8, device=v.device, dtype=torch.int32))
    return (bits.view(-1, 8) * w).sum(1).to(torch.uint8), n


def bitunpack(p, n, b):
    bits = ((p.to(torch.int32)[:, None] >> torch.arange(8, device=p.device, dtype=torch.int32)) & 1).reshape(-1)
    bits = bits[: n * b].view(n, b)
    return (bits * (1 << torch.arange(b, device=p.device, dtype=torch.int32))).sum(1).float()


class StateArm:
    def __init__(self, name, hi_heads=None, measure_at=64, phase_mode="hash", log_codes=False):
        assert name in ARMS and name != "pace48", name
        assert phase_mode in ("hash", "table"), phase_mode
        self.name, self.hi_heads, self.measure_at = name, hi_heads or {}, measure_at
        self.phase_mode, self.log_codes, self.code_log = phase_mode, log_codes, []
        self.t, self.res, self.phase = {}, {}, {}
        self.measured = {}     # layer -> dict(bytes, values, bits_per_value, roundtrip_ok)
        self.calls = 0

    # ---- Weyl dither for one store
    def _u(self, layer, shape, device, t):
        if self.phase_mode == "hash":
            H, dk, dv = shape[1:]
            h = torch.arange(H, device=device, dtype=torch.float64).view(H, 1, 1)
            r = torch.arange(dk, device=device, dtype=torch.float64).view(1, dk, 1)
            c = torch.arange(dv, device=device, dtype=torch.float64).view(1, 1, dv)
            e = (h * dk + r) * dv + c                                  # element counter (exact in float64)
            ph = torch.frac(e * ALPHA2).float()
            return torch.frac(ph + math.fmod(t * ALPHA, 1.0)).expand(shape).reshape(-1, G)
        key = (shape[1:], device)
        if key not in self.phase:
            e = torch.arange(math.prod(shape[1:]), device=device, dtype=torch.float64)
            self.phase[key] = torch.frac(e * ALPHA2).view(shape[1:]).float()
        c = math.fmod(t * ALPHA, 1.0)
        u = torch.frac(self.phase[key] + c)
        return u.expand(shape).reshape(-1, G)

    def _bits_rows(self, layer, shape, device):
        """[n,1] per-row bits for weyl644 (heads in hi_heads[layer] at 7 bit, rest 6)."""
        B, H, dk, dv = shape
        hb = torch.full((H,), 6, device=device, dtype=torch.float32)
        for h in self.hi_heads.get(layer, []):
            hb[h] = 7
        return hb.view(1, H, 1, 1).expand(B, H, dk, dv // G).reshape(-1, 1)

    @torch.no_grad()
    def store(self, S, layer, is_prefill):
        if self.name == "fp":
            return S
        self.calls += 1
        if is_prefill or layer not in self.t:
            self.t[layer] = 0
            self.res.pop(layer, None)
        t = self.t[layer]
        self.t[layer] = t + 1
        shape = S.shape
        x = S.float()
        r = self.res.get(layer)
        if self.name in ("ef8", "ef62") and r is not None and r.shape == x.shape:
            x = x + r.float()
        xf = x.reshape(-1, G)
        pack = {}
        if self.name == "rtn8":
            q, s, z = quant(xf, 8); out = deq(q, s, z); pack = dict(codes=(q, 8))
        elif self.name == "weyl8":
            q, s, z = quant(xf, 8, self._u(layer, shape, S.device, t)); out = deq(q, s, z); pack = dict(codes=(q, 8))
        elif self.name == "ef8":
            q, s, z = quant(xf, 8); out = deq(q, s, z)
            res = (xf - out).to(torch.float16)
            self.res[layer] = res.view(shape)
            pack = dict(codes=(q, 8), res16=res)
        elif self.name == "ef62":
            q, s, z = quant(xf, 6); out = deq(q, s, z)
            c = torch.round(4 * (xf - out) / s + 1.5).clamp_(0, 3)
            self.res[layer] = (s * (c - 1.5) / 4).view(shape)
            pack = dict(codes=(q, 6), res2=c)
        elif self.name == "weyl644":
            bits = self._bits_rows(layer, shape, S.device)
            q, s, z = quant(xf, bits, self._u(layer, shape, S.device, t)); out = deq(q, s, z)
            pack = dict(mixed=(q, bits))
        else:
            raise ValueError(self.name)
        if self.log_codes:
            self.code_log.append((layer, t, q.to(torch.int16).cpu()))
        if t == self.measure_at and layer not in self.measured:
            self._measure(layer, shape, out, s, z, pack)
        return out.view(shape).to(S.dtype)

    def _measure(self, layer, shape, out, s, z, pack):
        nbytes, ok = 0, True
        sc = s.reshape(-1).float().contiguous()                        # fp32 scale per group
        zz = z.reshape(-1).to(torch.int16)                              # integer zero per group
        nbytes += sc.numel() * 4 + zz.numel() * 2
        if "codes" in pack:
            q, b = pack["codes"]
            p, n = bitpack(q, b); nbytes += p.numel()
            qq = bitunpack(p, n, b).view(-1, G)
        else:
            q, bits = pack["mixed"]
            qq = torch.empty_like(q)
            for b in (6, 7):
                m = (bits.view(-1) == b)
                if m.any():
                    p, n = bitpack(q[m], b); nbytes += p.numel()
                    qq[m] = bitunpack(p, n, b).view(-1, G)
        rec = (qq - zz.float()[:, None]) * sc[:, None]
        ok = ok and torch.equal(rec, out)
        if "res16" in pack:
            nbytes += pack["res16"].numel() * 2
        if "res2" in pack:
            p, n = bitpack(pack["res2"], 2); nbytes += p.numel()
            ok = ok and torch.equal(bitunpack(p, n, 2).view(-1, G), pack["res2"])
        vals = math.prod(shape)
        self.measured[layer] = dict(bytes=int(nbytes), values=int(vals), batch=int(shape[0]),
                                    bits_per_value=nbytes * 8 / vals, roundtrip_ok=bool(ok))


@contextlib.contextmanager
def patched(arm: StateArm):
    """Patch update_recurrent_state; layer index from the cache layer's position in DynamicCache.layers."""
    Lin = cache_utils.LinearAttentionLayer
    orig = Lin.update_recurrent_state

    def upd(self, recurrent_states, state_idx: int = 0, **kw):
        idx = getattr(self, "_e63_idx", None)
        is_prefill = not self.is_recurrent_states_initialized[state_idx]
        recurrent_states = arm.store(recurrent_states, idx, is_prefill)
        return orig(self, recurrent_states, state_idx=state_idx, **kw)

    Lin.update_recurrent_state = upd
    try:
        yield arm
    finally:
        Lin.update_recurrent_state = orig


def make_cache(model):
    from transformers import DynamicCache
    c = DynamicCache(config=model.config)
    for i, l in enumerate(c.layers):
        l._e63_idx = i
    return c


def pace48_int8buf(model, calib_ids):
    """E-0054's published PACE-4/8 cell (Table 2, 6.44 resident bits): pace48() + int8 k/v decode buffer."""
    import statequant as sq
    from statequant.schedule import Schedule
    q = sq.pace48()
    q.schedule = Schedule(prefill=256, decode=8, buffer_bits=8, buffer="kv", buffer_in_prefill=True)
    q = sq.calibrate(model, q, calib_ids, period=getattr(q, "calibration_period", 256)) or q
    rep = sq.report(model, q)
    return q, rep
