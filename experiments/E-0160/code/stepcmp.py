"""E-0160 p1 step 1: STEP codec, first differing operation and head-state equality.
Compares, on identical input (real prompt-end states dumped by cap/fq125.py, and the E-0156 p3 synthetic generator seed 0):
  T  = statequant.step_quant.fit (torch; the authors' reference)         P = statequant kernels/_stepquant_triton.fit (the repository's CUDA default)
  F1 = fq125 engine codec FAST=1 (the scored path)                        F0 = fq125 engine codec FAST=0 (IEEE division as the repository)
  FR = codec given by --mod (a repaired module, default none)
usage: python stepcmp.py <fq125 module dir> <states dir|synth> <out json> [extra module name]"""
import sys, os, glob, json, importlib
import torch, triton, triton.language as tl
sys.path.insert(0, sys.argv[1])
import fq125
from fq125 import _half, _codes
from statequant.step_quant import fit as fit_T, _half as _half_t
from statequant.kernels._stepquant_triton import fit as fit_P
dev = 'cuda'
PLAN = '/SSD/actquant_rloop/E-0156/planfiles/plan_STEP579.pt'
fq125.load_plan(PLAN)

def fit_parts(x, bits, w, group=32):
    """copy of statequant.step_quant.fit returning the intermediates: r_full, c0, z1, c, z2, out."""
    x = x.float(); b = bits.to(x.device); wb = w.to(x.device)[None, :, :, None]
    integer = (b != 16)[None, :, None, None]
    qmax = (2.0 ** (b.clamp_max(8).float() - 1) - 1)[None, :, None, None].expand(1, -1, x.shape[2], 1).clone()
    r = _half_t((x.abs().mean(-1, keepdim=True).clamp_min(1e-20) / wb).sqrt()); r_full = r.expand_as(x).clone(); two = b == 2
    if two.any():
        xg = x[:, two].reshape(*x[:, two].shape[:-1], -1, group)
        r2 = _half_t((xg.abs().mean(-1).clamp_min(1e-20) / wb[:, two]).sqrt()); r_full[:, two] = r2.repeat_interleave(group, -1); qmax[:, two] = 3
    y0 = x / r_full
    c0 = _half_t(torch.where(integer, y0.abs() / qmax, 0).amax(-2, keepdim=True))
    def enc(cols):
        y = y0 / cols; z = torch.round(y).maximum(-qmax).minimum(qmax)
        if two.any():
            y2 = y[:, two]; z[:, two] = torch.where(y2 >= 0, 1., -1.) * torch.where(y2.abs() >= 2, 3., 1.)
        return z
    z1 = enc(c0); vv = r_full * z1; ww = wb.square() * integer
    num = (ww * vv * x).sum(-2, keepdim=True); den = (ww * vv.square()).sum(-2, keepdim=True)
    c = _half_t(torch.where(den > 0, num / den.clamp_min(1e-30), c0)); z2 = enc(c)
    return r_full, c0, z1, c, z2, torch.where(integer, r_full * c * z2, x.half().float())

@triton.jit
def _parts_fq(SSM, BITS, W, RR, C0, Z1, C1, Z2, OUT, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, FAST: tl.constexpr):
    """fq125._gga (engine layout [V,K] in memory, tile [K,V]) with the intermediates stored, canonical [R,H,K,V] outputs."""
    pid = tl.program_id(0); h = pid % H
    kk = tl.arange(0, K); vv = tl.arange(0, V)
    b = tl.load(BITS + h)
    x = tl.load(SSM + pid * K * V + kk[:, None] + vv[None, :] * K)
    w = tl.load(W + h * K + kk)
    two = b == 2
    qmax = tl.where(two, 3.0, ((1 << (b - 1)) - 1).to(tl.float32))
    ax = tl.abs(x)
    if b == 2:
        mg = tl.sum(tl.reshape(ax, [K, V // 32, 32]), 2) * (1.0 / 32)
        rg = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mg, 1e-20), w[:, None])))
        rr = tl.reshape(tl.broadcast_to(rg[:, :, None], [K, V // 32, 32]), [K, V])
    else:
        mf = tl.sum(ax, 1) * (1.0 / V)
        rf = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(mf, 1e-20), w)))
        rr = tl.broadcast_to(rf[:, None], [K, V])
    if FAST:
        y0 = x * tl.div_rn(1.0, rr); c0 = _half(tl.div_rn(tl.max(tl.abs(y0), 0), qmax)); z1 = _codes(y0 * tl.div_rn(1.0, c0)[None, :], two, qmax)
    else:
        y0 = tl.div_rn(x, rr); c0 = _half(tl.max(tl.div_rn(tl.abs(y0), qmax), 0)); z1 = _codes(tl.div_rn(y0, c0[None, :]), two, qmax)
    vq = rr * z1; ww = (w * w)[:, None]
    num = tl.sum((ww * vq) * x, 0); den = tl.sum(ww * (vq * vq), 0)
    c = _half(tl.where(den > 0, tl.div_rn(num, tl.maximum(den, 1e-30)), c0))
    if FAST: z2 = _codes(y0 * tl.div_rn(1.0, c)[None, :], two, qmax)
    else: z2 = _codes(tl.div_rn(y0, c[None, :]), two, qmax)
    o2 = pid * K * V + kk[:, None] * V + vv[None, :]
    tl.store(RR + o2, rr); tl.store(Z1 + o2, z1); tl.store(Z2 + o2, z2); tl.store(OUT + o2, (rr * c[None, :]) * z2)
    tl.store(C0 + pid * V + vv, c0); tl.store(C1 + pid * V + vv, c)

def parts_fq(s, bits, w, fast):
    """s [R,H,V,K] engine layout -> r_full, c0, z1, c, z2, out canonical [R,H,K,V] (integer heads only meaningful)."""
    R, H, V, K = s.shape; s = s.contiguous()
    o = [torch.zeros(R, H, K, V, device=dev) for _ in range(4)]; c0 = torch.zeros(R, H, V, device=dev); c1 = torch.zeros(R, H, V, device=dev)
    sel = torch.nonzero((bits != 16) & (bits != 32)).flatten()
    for h in sel.tolist():   # one program per (row, head) of the integer heads only
        pass
    b32 = bits.to(dev, torch.int32); wd = w.to(dev).float().contiguous()
    # launch over all (row, head); 16-bit heads: bits==16 -> b-1 shifts fine, outputs ignored
    b_ = torch.where(b32 == 16, torch.full_like(b32, 8), b32)
    _parts_fq[(R * H,)](s, b_, wd, o[0], c0, o[1], c1, o[2], o[3], H=H, K=K, V=V, FAST=int(fast), num_warps=8, enable_fp_fusion=False)
    return o[0], c0, o[1], c1, o[2], o[3]

def engine_round(s, j, fast):
    """fq125.apply_prefill (MODE 0) on s [R,H,V,K]; returns canonical [R,H,K,V]."""
    R = s.shape[0]; ssm = torch.zeros(R + 1, *s.shape[1:], device=dev); ssm[1:] = s
    fq125.S['fast'] = bool(fast)
    fq125.apply_prefill(ssm, torch.arange(1, R + 1, device=dev, dtype=torch.int32), j)
    return ssm[1:].transpose(-1, -2).contiguous()

def rel(a, b):
    d = (a - b).abs().flatten(2).amax(-1); m = b.abs().flatten(2).amax(-1).clamp_min(1e-30); return d / m, d

ACC = {}
def tally(name, a, b, bits):
    """a, b [R,H,...]: per width: head-states, unequal head-states, max relative error (to max|b| per head)."""
    r, d = rel(a, b)
    for wd in sorted(set(bits.tolist())):
        sel = (bits == wd).to(dev)
        if wd == 32: continue
        c = ACC.setdefault(name, {}).setdefault(int(wd), dict(n=0, unequal=0, max_rel=0.0))
        c['n'] += int(r[:, sel].numel()); c['unequal'] += int((d[:, sel] > 0).sum()); c['max_rel'] = max(c['max_rel'], float(r[:, sel].max()))

def run(j, s):
    bits, w = fq125.S['plan'][j]; bits = bits.to(dev); w = w.to(dev)
    x = s.transpose(-1, -2).contiguous()                      # canonical [R,H,K,V]
    T = fit_T(x, bits, w); P = fit_P(x, bits.int(), w.float().contiguous())
    F1 = engine_round(s, j, True); F0 = engine_round(s, j, False)
    for n, (a, b) in dict(F1_vs_T=(F1, T), F0_vs_T=(F0, T), P_vs_T=(P, T), F1_vs_P=(F1, P), F0_vs_P=(F0, P)).items(): tally(n, a, b, bits.cpu())
    # first-operation analysis (integer heads): torch intermediates vs engine-style intermediates (FAST 0 / 1)
    tr = fit_parts(x, bits, w); assert torch.equal(tr[5], T)
    for fast in (0, 1):
        fp = parts_fq(s, bits, w, fast)
        for nm, i in (('r', 0), ('c0', 1), ('z1', 2), ('c', 3), ('z2', 4), ('out', 5)):
            a = fp[i]; b = tr[i].reshape(a.shape) if nm in ('c0', 'c') else tr[i]
            if nm in ('c0', 'c'): b = tr[i].reshape(a.shape)
            int_sel = ((bits != 16)).to(dev)
            if nm == 'out': pass
            ne = (a[:, int_sel] != b[:, int_sel]).flatten(2).any(-1)
            c = ACC.setdefault(f'first_op_fast{fast}_vs_T', {}).setdefault(nm, dict(head_states=0, unequal=0))
            c['head_states'] += int(ne.numel()); c['unequal'] += int(ne.sum())
    # does the engine kernel equal its own parts output? (consistency of the debug kernel)
    for fast, F in ((1, F1), (0, F0)):
        fp = parts_fq(s, bits, w, fast); ok = (bits != 16).to(dev)
        c = ACC.setdefault('debug_kernel_vs_engine', {}).setdefault(f'fast{fast}', dict(unequal=0))
        c['unequal'] += int((fp[5][:, ok] != F[:, ok]).sum())

mode = sys.argv[2]; out = sys.argv[3]
if mode == 'synth':
    torch.manual_seed(0); H, K, V = 32, 128, 128; B = 4
    for j in range(24):
        S_ = torch.randn(B, H, V, K, device=dev) * 0.05 * torch.rand(1, H, 1, 1, device=dev).exp() + torch.randn(B, H, V, K, device=dev).pow(3) * 0.01
        run(j, S_)
else:
    files = sorted(glob.glob(mode + '/pre_L*.pt'))
    for f in files:
        d = torch.load(f); run(d['layer'], d['state'].to(dev))
    ACC['files'] = len(files); ACC['rows_total'] = sum(torch.load(f)['rows'] for f in files)
json.dump(ACC, open(out, 'w'), indent=1); print(json.dumps(ACC))
