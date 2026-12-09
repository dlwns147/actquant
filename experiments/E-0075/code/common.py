"""E-0075 shared pieces: the codec menu, a per-row vectorised copy of E-0067's fit_codes, the dev split, paths.

Menu (prereg item 1): RTN / Weyl at 2, 4, 6, 8 b (GGA@44's widths) x PW-S8 queue off / on = 16 options, plus the fp16
pivot (option 16, GGA's 32 pivots). The PW queue is kept exact (fp32, StateQuant ``PureWrite(queue='fp32')``): the
stored logical state is O + R with R = the last m = 8 pure writes propagated exactly, O = Q(S_new - R) re-rounded every
decoded token (Alg. 1 with an fp32 queue). Byte cost (DP units of 1/32 b per value): 32 b + 33 if PW
(8 m (d_k + d_v + 8) / (d_k d_v) = 1.03125 b = 33/32 b at d = 128, m = 8); pivot 16 b.
"""
import json
import math

import numpy as np
import torch

E75 = "/SSD/actquant_rloop/work/rloop/experiments/E-0075"
E67 = "/SSD/actquant_rloop/work/rloop/experiments/E-0067"
PLAN = f"{E67}/results/gga_plan.pt"
FP_ROWS = f"{E67}/results/raw/fp.jsonl"
TAU = f"{E67}/results/tf/all/tf_fp.npz"
PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
THINK_END, IM_END, EOT = 248069, 248046, 248044
ALPHA = (math.sqrt(5.0) - 1.0) / 2.0
ALPHA2 = math.sqrt(2.0) - 1.0
M = 8
OPTS = [(b, r, pw) for pw in (0, 1) for r in ("rtn", "weyl") for b in (2, 4, 6, 8)]   # index 0..15
PIVOT = 16
OPT_NAMES = [f"{r}{b}{'+pw' if pw else ''}" for b, r, pw in OPTS] + ["fp16"]
UNITS = [32 * b + (33 if pw else 0) for b, r, pw in OPTS] + [32 * 16]
SPLIT_SEED = 75000


def split():
    """E-0067's 100 dev ids (fp.jsonl order) -> A, B (50 / 50) by a numpy permutation, seed 75000."""
    ids = [json.loads(l)["idx"] for l in open(FP_ROWS)]
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(ids))
    return [ids[i] for i in sorted(perm[:50])], [ids[i] for i in sorted(perm[50:])]


def _half(x):
    return x.clamp(2 ** -24, 65504).half().float()


def weyl_phase(H, dk, dv, device):
    h = torch.arange(H, device=device, dtype=torch.float64).view(H, 1, 1)
    r = torch.arange(dk, device=device, dtype=torch.float64).view(1, dk, 1)
    c = torch.arange(dv, device=device, dtype=torch.float64).view(1, 1, dv)
    return torch.frac(((h * dk + r) * dv + c) * ALPHA2).float()          # [H, dk, dv] (E-0067 weyl_u before t)


def weyl_u_t(ph, t):
    return torch.frac(ph + math.fmod(t * ALPHA, 1.0))                     # == statecodecs.weyl_u(...)[0]


def fit_multi(x, bits, weyl, w, u, group=32):
    """E-0067 fit_codes for every row at its own width / rounding. x [O, H, K, V] fp32; bits [O] long in {2,4,6,8};
    weyl [O] bool; w [H, K]; u [H, K, V] (Weyl phase at this store). Returns the reconstruction [O, H, K, V]."""
    O, H, K, V = x.shape
    wb = w[None, :, :, None]
    two = (bits == 2).view(O, 1, 1, 1)
    qmax = torch.where(bits == 2, 3.0, 2.0 ** (bits.float() - 1) - 1).view(O, 1, 1, 1)
    r_row = _half((x.abs().mean(-1, keepdim=True).clamp_min(1e-20) / wb).sqrt())
    r2 = _half((x.view(O, H, K, V // group, group).abs().mean(-1).clamp_min(1e-20) / wb).sqrt())
    r_full = torch.where(two, r2.repeat_interleave(group, -1), r_row.expand_as(x))
    y0 = x / r_full
    c = _half((y0.abs() / qmax).amax(-2, keepdim=True))
    wy = weyl.view(O, 1, 1, 1)

    def encode(cols, dither):
        y = y0 / cols
        zr = torch.round(y).maximum(-qmax).minimum(qmax)
        z2r = torch.where(y >= 0, 1., -1.) * torch.where(y.abs() >= 2, 3., 1.)
        z = torch.where(two, z2r, zr)
        if dither:
            zw = torch.floor(y + u).maximum(-qmax).minimum(qmax)
            z2w = (2 * torch.floor((y + 1) / 2 + u) - 1).clamp(-3, 3)
            z = torch.where(wy, torch.where(two, z2w, zw), z)
        return z
    z = encode(c, False)
    vv = r_full * z
    ww = wb.square()
    num = (ww * vv * x).sum(-2, keepdim=True)
    den = (ww * vv.square()).sum(-2, keepdim=True)
    c = _half(torch.where(den > 0, num / den.clamp_min(1e-30), c))
    z = encode(c, bool(weyl.any()))
    return r_full * c * z


def load_plan():
    d = torch.load(PLAN, map_location="cpu")
    return {k: (b.clone(), w.clone()) for k, (b, w) in d["plan"].items()}


def plan_options(plan):
    """GGA@44's locked plan as menu indices [L, H] (RTN, no PW; 16 = pivot)."""
    L = len(plan)
    out = np.zeros((L, 32), dtype=int)
    for l in range(L):
        for h, b in enumerate(plan[l][0].tolist()):
            out[l, h] = PIVOT if b == 16 else OPTS.index((b, "rtn", 0))
    return out
