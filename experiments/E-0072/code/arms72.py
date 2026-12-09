"""E-0072 fixed-width GDN-state arms (state only; W, KV, conv state BF16) on Qwen3.5-4B.

Store point / grid: E-0064 arms.py (update_recurrent_state hook; HybridQuant asymmetric uniform grid).
Arms (name = <rounding><bits>[a]):
  rtn6, rtn7     round-to-nearest, E-0064 per-store dynamic scale: one (fp32 scale, int16 zero) per 128 values along d_v
  weyl6, weyl7   q = floor(x/s + u), u = frac(phi_e + t*alpha), phi_e = frac(e (sqrt2 - 1)),
                 e = (head d_k + row) d_v + col (E-0064 index-recomputed phase); the whole phase is float64 here
                 (E-0064 cast phi_e to fp32 before adding t*alpha); u is cast to fp32 once, capped below 1.
  rtn6a, weyl6a  anchored persistent scale: one (fp32 scale, int16 zero) per (layer, head), fixed from calib.py (min /
                 max of every stored fp state over 32 WikiText-2 windows), 6-bit codes; codes outside [0, 63] are
                 clipped and COUNTED (per layer / head, and per store-index bucket).
Dynamic arms log the per-head scale (mean over groups and batch) at store indices LOG_T (scale-drift record).
Bytes: packed at store 64 (E-0064 _measure): codes + per-group scale / zero (dynamic) or codes only (anchored; the
per-head constants are model-wide, reported separately) + an int32 store counter per sequence for Weyl.
"""
from __future__ import annotations

import contextlib
import math

import torch
from transformers import cache_utils

import arms as A64            # E-0064: bitpack, bitunpack, make_cache, grid

ALPHA = (math.sqrt(5.0) - 1.0) / 2.0
ALPHA2 = math.sqrt(2.0) - 1.0
G = 128
ARMS = ("fp", "rtn6", "weyl6", "rtn7", "weyl7", "rtn6a", "weyl6a")
LOG_T = (0, 1, 4, 16, 64, 256, 1024, 2048, 4096, 8191, 16383)
BUCKETS = (0, 1, 64, 1024, 4096, 1 << 30)          # clip-count buckets over the store index t
U_MAX = 1.0 - 2.0 ** -24


def weyl_u64(shape, device, t):
    """[B, H, dk, dv] fp32 dither; every step of the phase in float64."""
    H, dk, dv = shape[1:]
    h = torch.arange(H, device=device, dtype=torch.float64).view(H, 1, 1)
    r = torch.arange(dk, device=device, dtype=torch.float64).view(1, dk, 1)
    c = torch.arange(dv, device=device, dtype=torch.float64).view(1, 1, dv)
    e = (h * dk + r) * dv + c
    u = torch.frac(torch.frac(e * ALPHA2) + math.fmod(t * ALPHA, 1.0))
    return u.float().clamp_(max=U_MAX).expand(shape)


class Arm72:
    def __init__(self, name, anchor=None, measure_at=64):
        assert name in ARMS, name
        self.name, self.measure_at = name, measure_at
        self.bits = int(name[-2] if name.endswith("a") else name[-1]) if name != "fp" else 16
        self.weyl = name.startswith("weyl")
        self.anchored = name.endswith("a")
        if self.anchored:
            assert anchor is not None, "anchored arm needs calib.py output"
            assert anchor["bits"] == self.bits
            self.a_scale = {int(k): v.float() for k, v in anchor["scale"].items()}   # layer -> [H]
            self.a_zero = {int(k): v.float() for k, v in anchor["zero"].items()}
            self._dev = {}
        self.t, self.measured = {}, {}
        self.scale_log = {}          # (layer, t) -> [H] mean group scale (dynamic arms)
        self.clip = {}               # layer -> [H] clipped codes ; total values per layer in self.nval
        self.clip_lo, self.clip_hi = {}, {}
        self.clip_bucket = {}        # (layer, bucket) -> [clipped, values]
        self.nval = {}
        self.calls = 0

    def reset_counters(self):
        self.t = {}

    def _anchor(self, layer, device):
        k = (layer, device)
        if k not in self._dev:
            self._dev[k] = (self.a_scale[layer].to(device), self.a_zero[layer].to(device))
        return self._dev[k]

    @torch.no_grad()
    def store(self, S, layer, is_prefill):
        if self.name == "fp":
            return S
        self.calls += 1
        if is_prefill or layer not in self.t:
            self.t[layer] = 0
        t = self.t[layer]
        self.t[layer] = t + 1
        shape = S.shape
        B, H, dk, dv = shape
        x = S.float()
        qmax = 2 ** self.bits - 1
        u = weyl_u64(shape, S.device, t) if self.weyl else None
        if not self.anchored:
            xf = x.reshape(-1, G)
            q, s, z = A64.quant(xf, self.bits, None if u is None else u.reshape(-1, G))
            out = A64.deq(q, s, z)
            if t in LOG_T:
                self.scale_log[(layer, t)] = s.view(B, H, -1).mean((0, 2)).cpu()
            if t == self.measure_at and layer not in self.measured:
                self._measure(layer, shape, out, q, s, z)
            return out.view(shape).to(S.dtype)
        sc, zr = self._anchor(layer, S.device)
        sc4, zr4 = sc.view(1, H, 1, 1), zr.view(1, H, 1, 1)
        y = x / sc4
        r = torch.round(y) if u is None else torch.floor(y + u)
        code = r + zr4
        lo, hi = code < 0, code > qmax
        q = code.clamp(0, qmax)
        out = (q - zr4) * sc4
        cl = (lo | hi)
        per_h = cl.sum((0, 2, 3)).double().cpu()
        self.clip[layer] = self.clip.get(layer, torch.zeros(H, dtype=torch.float64)) + per_h
        self.clip_lo[layer] = self.clip_lo.get(layer, torch.zeros(H, dtype=torch.float64)) + lo.sum((0, 2, 3)).double().cpu()
        self.clip_hi[layer] = self.clip_hi.get(layer, torch.zeros(H, dtype=torch.float64)) + hi.sum((0, 2, 3)).double().cpu()
        self.nval[layer] = self.nval.get(layer, 0) + B * dk * dv     # per head
        bk = max(i for i, b in enumerate(BUCKETS[:-1]) if t >= b)
        c = self.clip_bucket.setdefault((layer, bk), [0.0, 0.0])
        c[0] += float(per_h.sum()); c[1] += float(B * H * dk * dv)
        if t == self.measure_at and layer not in self.measured:
            p, n = A64.bitpack(q, self.bits)
            rec = (A64.bitunpack(p, n, self.bits).view(shape) - zr4) * sc4
            nb = p.numel() + (4 * B if self.weyl else 0)
            self.measured[layer] = dict(bytes=int(nb), values=int(math.prod(shape)), batch=B,
                                        bits_per_value=nb * 8 / math.prod(shape), roundtrip_ok=bool(torch.equal(rec, out)),
                                        const_bytes_model_wide=int(H * 6))
        return out.to(S.dtype)

    def _measure(self, layer, shape, out, q, s, z):
        B = shape[0]
        sc = s.reshape(-1).float().contiguous(); zz = z.reshape(-1).to(torch.int16)
        p, n = A64.bitpack(q, self.bits)
        qq = A64.bitunpack(p, n, self.bits).view(-1, G)
        rec = (qq - zz.float()[:, None]) * sc[:, None]
        nb = sc.numel() * 4 + zz.numel() * 2 + p.numel() + (4 * B if self.weyl else 0)
        vals = math.prod(shape)
        self.measured[layer] = dict(bytes=int(nb), values=int(vals), batch=B, bits_per_value=nb * 8 / vals,
                                    roundtrip_ok=bool(torch.equal(rec, out)))

    def summary(self):
        d = {}
        if self.measured:
            m = self.measured
            d["measured"] = {"layers": len(m), "bits_per_value": sum(v["bytes"] for v in m.values()) * 8 /
                             sum(v["values"] for v in m.values()),
                             "bytes_per_seq": sum(v["bytes"] for v in m.values()) / next(iter(m.values()))["batch"],
                             "roundtrip_ok_all": all(v["roundtrip_ok"] for v in m.values()),
                             "const_bytes_model_wide": sum(v.get("const_bytes_model_wide", 0) for v in m.values()),
                             "basis": "packed tensors nbytes at store 64 (first batch)"}
        if self.clip:
            tot_c = sum(float(v.sum()) for v in self.clip.values())
            tot_v = sum(self.nval[k] * len(self.clip[k]) for k in self.clip)
            d["clip"] = {"rate_all": tot_c / tot_v,
                         "rate_lo": sum(float(v.sum()) for v in self.clip_lo.values()) / tot_v,
                         "rate_hi": sum(float(v.sum()) for v in self.clip_hi.values()) / tot_v,
                         "by_layer": {k: float(v.sum()) / (self.nval[k] * len(v)) for k, v in self.clip.items()},
                         "by_layer_head": {k: (v / self.nval[k]).tolist() for k, v in self.clip.items()},
                         "by_t_bucket": {f"{BUCKETS[b]}-{BUCKETS[b + 1]}": None for b in range(len(BUCKETS) - 1)}}
            agg = {}
            for (l, b), (c, n) in self.clip_bucket.items():
                a = agg.setdefault(b, [0.0, 0.0]); a[0] += c; a[1] += n
            for b, (c, n) in agg.items():
                d["clip"]["by_t_bucket"][f"{BUCKETS[b]}-{BUCKETS[b + 1]}"] = c / n
        if self.scale_log:
            d["scale_log"] = {f"{l}:{t}": v.tolist() for (l, t), v in self.scale_log.items()}
        return d


@contextlib.contextmanager
def patched(arm):
    """E-0064 patched() for an Arm72."""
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


make_cache = A64.make_cache
