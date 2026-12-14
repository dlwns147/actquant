"""E-0067 state codecs on Qwen3.5 GatedDeltaNet recurrent states (state only; W, KV, conv state BF16).

GGA@44 (arXiv 2610.39931) = StateQuant's ``GGA(4)`` (E-0054 clone @71d6db6, methods_ext/gga.py, implemented from the
paper: STEP dual-axis candidate quantizers, menu {2,4,6,8}, 32 fp16 pivots, two-stage global DP with the
squared-writeback-adjoint-weighted cost of Eq. 8; calibrated here by calib_gga.py and frozen in results/gga_plan.pt).
PW-S8 = StateQuant's ``PureWrite(base, m=8)`` (Alg. 1: last 8 pure writes as FP8 E4M3 (p, v) pairs with FP32 per-vector
scales, propagated by A_t, merged into the old state after the readout, old state re-rounded every decoded token).
Prefill follows the base path: full precision inside the prompt, rounded at the prompt end; every decode token rounded.

Rounding (the only thing the -rtn / -weyl arms change): ``GGACodec.quantize`` re-implements step_quant.fit with the
codes split out. The scale fit is identical in both arms (r per key row / group-32 row factor for 2-bit heads, c per
value column, absmax bound then one weighted LS refit with the RTN codes held fixed, all fp16); only the FINAL code
z differs:
  rtn   z = clamp(round(y), +-qmax); 2-bit heads: z = sign(y) * (1 if |y| < 2 else 3)   (== step_quant.fit bit for bit)
  weyl  z = clamp(floor(y + u), +-qmax); 2-bit heads (levels -3,-1,1,3): z = clamp(2 floor((y + 1) / 2 + u) - 1, -3, 3)
with u = frac(phi_e + t * alpha) the E-0064 index-recomputed Weyl phase (phi_e = frac(e (sqrt2 - 1)), e = (h d_k + row)
d_v + col, float64; alpha = (sqrt5 - 1) / 2; t = the layer's store index since the batch started, t = 0 at the
prompt-end store; no table). Stored extra: one int32 store counter per sequence (counted in ``bytes_formula``).
FP16 pivots are cast to fp16 in both arms (no dither).
"""
from __future__ import annotations

import math

import torch

from statequant.methods_ext.gga import GGA, PureWrite
from statequant.schedule import Schedule
from statequant.step_quant import _half

ALPHA = (math.sqrt(5.0) - 1.0) / 2.0
ALPHA2 = math.sqrt(2.0) - 1.0
ARMS = ("fp", "gga-rtn", "gga-weyl", "gga+pw-rtn", "gga+pw-weyl", "pace48")


def weyl_u(shape, device, t):
    """E-0064 StateArm._u (phase_mode 'hash') without the final reshape: [B, H, d_k, d_v] fp32 dither in [0, 1)."""
    H, dk, dv = shape[1:]
    h = torch.arange(H, device=device, dtype=torch.float64).view(H, 1, 1)
    r = torch.arange(dk, device=device, dtype=torch.float64).view(1, dk, 1)
    c = torch.arange(dv, device=device, dtype=torch.float64).view(1, 1, dv)
    e = (h * dk + r) * dv + c
    ph = torch.frac(e * ALPHA2).float()
    return torch.frac(ph + math.fmod(t * ALPHA, 1.0)).expand(shape)


def fit_codes(x, bits, w, group=32, u=None):
    """step_quant.fit with the codes returned. x [B,H,K,V]; bits [H]; w [H,K]. Returns (recon, z, r_full, c, integer)."""
    x = x.float()
    b = bits.to(x.device)
    wb = w.to(x.device)[None, :, :, None]
    integer = (b != 16)[None, :, None, None]
    qmax = (2.0 ** (b.clamp_max(8).float() - 1) - 1)[None, :, None, None].expand(1, -1, x.shape[2], 1).clone()
    r = _half((x.abs().mean(-1, keepdim=True).clamp_min(1e-20) / wb).sqrt())
    r_full = r.expand_as(x).clone()
    two = b == 2
    if two.any():
        xg = x[:, two].reshape(*x[:, two].shape[:-1], -1, group)
        r2 = _half((xg.abs().mean(-1).clamp_min(1e-20) / wb[:, two]).sqrt())
        r_full[:, two] = r2.repeat_interleave(group, -1)
        qmax[:, two] = 3
    y0 = x / r_full
    c = _half(torch.where(integer, y0.abs() / qmax, 0).amax(-2, keepdim=True))

    def encode(cols, uu):
        y = y0 / cols
        if uu is None:
            z = torch.round(y).maximum(-qmax).minimum(qmax)
            if two.any():
                y2 = y[:, two]
                z[:, two] = torch.where(y2 >= 0, 1., -1.) * torch.where(y2.abs() >= 2, 3., 1.)
        else:
            z = torch.floor(y + uu).maximum(-qmax).minimum(qmax)
            if two.any():
                z[:, two] = (2 * torch.floor((y[:, two] + 1) / 2 + uu[:, two]) - 1).clamp(-3, 3)
        return z
    z = encode(c, None)
    vv = r_full * z
    ww = wb.square() * integer
    num = (ww * vv * x).sum(-2, keepdim=True)
    den = (ww * vv.square()).sum(-2, keepdim=True)
    c = _half(torch.where(den > 0, num / den.clamp_min(1e-30), c))
    z = encode(c, u)
    return torch.where(integer, r_full * c * z, x.half().float()), z, r_full, c, integer


def bitpack(q, b):
    v = q.reshape(-1).to(torch.int32)
    bits = ((v[:, None] >> torch.arange(b, device=v.device, dtype=torch.int32)) & 1).reshape(-1)
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat([bits, bits.new_zeros(pad)])
    return (bits.view(-1, 8) * (1 << torch.arange(8, device=v.device, dtype=torch.int32))).sum(1).to(torch.uint8), v.numel()


def bitunpack(p, n, b):
    bits = ((p.to(torch.int32)[:, None] >> torch.arange(8, device=p.device, dtype=torch.int32)) & 1).reshape(-1)
    bits = bits[: n * b].view(n, b)
    return (bits * (1 << torch.arange(b, device=p.device, dtype=torch.int32))).sum(1)


class GGACodec(GGA):
    """The frozen GGA@4 plan (results/gga_plan.pt) with RTN or Weyl final codes. torch path only (no triton)."""

    def __init__(self, plan_path, rounding="rtn", measure_at=64):
        assert rounding in ("rtn", "weyl")
        d = torch.load(plan_path, map_location="cpu")
        super().__init__(d["bits"], pivots=d["pivots"], group=d["group"], backend="torch")
        self.candidates = d["candidates"]
        self.plan = {k: (b, w) for k, (b, w) in d["plan"].items()}
        self.masks = {k: b == 16 for k, (b, w) in self.plan.items()}
        self.schedule = Schedule(prefill=1 << 30, decode=1, buffer_bits=0, prompt_end=True)
        self.rounding, self.measure_at = rounding, measure_at
        self.name = f"GGA@44-{rounding}"
        self.t, self.measured, self._pd = {}, {}, {}

    def reset_counters(self):
        self.t = {}

    def quantize(self, S, layer):
        bits, w = self.plan[layer]
        key = (layer, S.device)
        if key not in self._pd:
            self._pd[key] = (bits.to(S.device), w.to(S.device))
        bd, wd = self._pd[key]
        t = self.t.get(layer, 0)
        self.t[layer] = t + 1
        u = weyl_u(S.shape, S.device, t) if self.rounding == "weyl" else None
        out, z, r_full, c, integer = fit_codes(S, bd, wd, self.group, u)
        if t == self.measure_at and layer not in self.measured:
            self._measure(layer, S, out, z, r_full, c, bd)
        return out.to(S.dtype)

    def _measure(self, layer, S, out, z, r_full, c, bd):
        """Pack one store into byte tensors (per head: b-bit codes, fp16 row / group-32 row factors and column
        factors; pivots fp16), unpack, compare with the fake-quantized state, count bytes."""
        B, H, K, V = S.shape
        nbytes, ok = 0, True
        for h in range(H):
            b = int(bd[h])
            if b == 16:
                p = S[:, h].float().half()
                nbytes += p.numel() * 2
                ok = ok and torch.equal(p.float(), out[:, h])
                continue
            qmax = 3 if b == 2 else 2 ** (b - 1) - 1
            off = ((z[:, h] + 3) / 2) if b == 2 else (z[:, h] + qmax)
            pk, n = bitpack(off, b)
            nbytes += pk.numel()
            zz = bitunpack(pk, n, b).view_as(off).float()
            zz = zz * 2 - 3 if b == 2 else zz - qmax
            rows = r_full[:, h, :, ::self.group] if b == 2 else r_full[:, h, :, :1]       # fp16 row factors
            cols = c[:, h]                                                                  # fp16 column factors
            nbytes += rows.numel() * 2 + cols.numel() * 2
            rr = rows.half().float().repeat_interleave(self.group if b == 2 else V, -1)
            rec = rr * cols.half().float() * zz
            ok = ok and torch.equal(rec, out[:, h])
        if self.rounding == "weyl":
            nbytes += 4 * B                       # the int32 store counter t per sequence
        self.measured[layer] = dict(bytes=int(nbytes), values=int(S.numel()), batch=B,
                                    bits_per_value=nbytes * 8 / S.numel(), roundtrip_ok=bool(ok))


def bytes_formula(plan, d_k=128, d_v=128, group=32, pw_m=0, weyl=False):
    """Persistent bytes per sequence over all GDN heads (App. B.5 accounting + counters):
    codes b d_k d_v / 8; fp16 row (d_k) and column (d_v) factors, 2-bit heads d_k d_v / group row factors instead of d_k;
    pivots fp16; PW: m (d_k + d_v + 8) per head for every head (pivots included, as the paper's layout) + an int32
    queue counter per layer; Weyl: one int32 store counter per sequence."""
    tot, n_heads = 0.0, 0
    for b, _ in plan.values():
        for bb in b.tolist():
            n_heads += 1
            if bb == 16:
                tot += 2 * d_k * d_v
                continue
            tot += bb * d_k * d_v / 8 + 2 * d_v + (2 * d_k * d_v // group if bb == 2 else 2 * d_k)
    if pw_m:
        tot += n_heads * pw_m * (d_k + d_v + 8) + 4 * len(plan)
    if weyl:
        tot += 4
    return dict(bytes=tot, bits_per_value=tot * 8 / (n_heads * d_k * d_v), heads=n_heads)


def make_arm(name, plan_path):
    """Returns (statequant method or None for fp, codec-with-counters or None)."""
    if name == "fp":
        return None, None
    if name.startswith("gga"):
        rounding = name.rsplit("-", 1)[1]
        base = GGACodec(plan_path, rounding)
        if "+pw" in name:
            return PureWrite(base, m=8, prefill="end", name=f"GGA@44+PW-S8-{rounding}"), base
        return base, base
    raise ValueError(name)
