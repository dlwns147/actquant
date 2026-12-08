"""E-0050 shared code. Reuses E-0049's code unchanged (common49: model loading, STEP-style quantizer q_state, batched
quantized-writeback GDN patch, MATH-500 data) and E-0049's calibration (alloc.json: GGA cost, GGA allocations, the 32
pivots; w.pt: STEP row-impact factors). New here: the update categories (lost / reversed), the arm tables with the DIR and
ACC allocations, the verdict item list, and the M1 / M2 writeback edits of the mechanism intervention."""
from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, "/NAS/SJ/actquant/rloop/experiments/E-0049/code")
import common49 as c49  # noqa: E402
from common49 import (FP_BITS, PIV_BITS, WB, _prep, install, load, load_w, log, math_items, math_prompt,  # noqa: E402,F401
                      q_state, wiki_text, write_jsonl)
import torch  # noqa: E402

EXP = "/NAS/SJ/actquant/rloop/experiments/E-0050"
E49 = "/NAS/SJ/actquant/rloop/experiments/E-0049"
CAL49 = E49 + "/results/calib"
TRACE49 = E49 + "/results/trace"
MENU = [2, 4, 6, 8]
ARMS = ["fp", "uni4", "gga4", "dir4", "acc4", "uni6", "gga6", "dir6", "acc6"]
GROUP = {"uni4": "uniform", "gga4": "GGA", "dir4": "DIR", "acc4": "ACC", "uni6": "uniform", "gga6": "GGA", "dir6": "DIR",
         "acc6": "ACC", "fp": "fp"}


# --------------------------------------------------------------------------------------------------- items
def verdict_items():
    """the 300 MATH-500 test problems NOT used by E-0049 (E-0049 = math_items(200, seed 490490)), sorted by index."""
    rows = [json.loads(x) for x in open(c49.MATH)]
    used = {it["idx"] for it in math_items(200)}
    return [dict(rows[i], idx=i) for i in range(len(rows)) if i not in used]


# --------------------------------------------------------------------------------------------------- quantizer + step
def q_step(X, bits, w, iters=2):
    """identical arithmetic to common49.q_state (STEP branch, no naive) but also returns the code step of each element
    (R_i c_j for INT>=4; 2 R_i c_j for INT2, whose levels are odd integers; 0 for FP16 pivots / FP)."""
    N, H, dk, dv = X.shape
    b = bits.to(X.device).view(N, H, 1, 1)
    is2 = b == 2
    qm = torch.where(is2, torch.full_like(b, 3), (2 ** (b.clamp(max=8) - 1) - 1)).float()
    wv = w.view(1, H, dk, 1)
    m = X.abs().mean(-1, keepdim=True)
    m2 = X.abs().view(N, H, dk, dv // 32, 32).mean(-1, keepdim=True).expand(N, H, dk, dv // 32, 32).reshape(N, H, dk, dv)
    R = torch.where(is2, m2, m.expand_as(X)).clamp_min(1e-20).sqrt() * wv.rsqrt()
    R = R.half().float().clamp_min(1e-12)
    Y = X / R
    c = (Y.abs().amax(-2, keepdim=True) / qm).half().float().clamp_min(1e-12)
    w2 = wv ** 2
    for _ in range(iters):
        z = c49._levels(Y / c, qm, is2)
        v = R * z
        num = (w2 * v * X).sum(-2, keepdim=True)
        den = (w2 * v * v).sum(-2, keepdim=True)
        cn = num / den.clamp_min(1e-30)
        c = torch.where((den > 0) & (cn > 1e-12), cn, c).half().float().clamp_min(1e-12)
    z = c49._levels(Y / c, qm, is2)
    out = R * c * z
    step = R * c * torch.where(is2, 2.0, 1.0)
    out = torch.where(b == PIV_BITS, X.half().float(), out)
    out = torch.where(b >= FP_BITS, X, out)
    step = torch.where(b >= PIV_BITS, torch.zeros_like(step), step)
    return out, step


def cats(u, r, step):
    """update categories per element. u = S_cand - S_prev (the update the recurrence asks for), r = S_stored - S_prev
    (the realized change), step = code step. reversed: r.u < 0. lost: not reversed, |u| < step/2 (below half a
    quantization step) and less than half of it survives (|r| < |u|/2)."""
    rev = (u * r) < 0
    lost = (~rev) & (u.abs() < 0.5 * step) & (r.abs() < 0.5 * u.abs())
    return lost, rev


# --------------------------------------------------------------------------------------------------- arms
def arm_tables(alloc49, alloc50, rec, H=32):
    out = {}
    for a in ARMS:
        t = {}
        for li, l in enumerate(rec):
            if a == "fp":
                row = [FP_BITS] * H
            elif a == "uni4":
                row = [4] * H
            elif a == "uni6":
                row = [6] * H
            elif a.startswith("gga"):
                row = alloc49["alloc"][a][li]
            else:
                row = alloc50["alloc"][a][li]
            t[l] = [int(x) for x in row]
        out[a] = t
    return out


def set_rows(arms, tables, rec, w, dev="cuda:0"):
    WB.bits = {l: torch.tensor([tables[a][l] for a in arms], device=dev, dtype=torch.int64) for l in rec}
    WB.naive = torch.zeros(len(arms), dtype=torch.bool, device=dev)
    WB.w = w


# --------------------------------------------------------------------------------------------------- mechanism
class Mech:
    """M1 / M2 edits on rows [base, M1, M2] (all uni4) for the selected heads. The feasible set F of (head, step) is
    decided on the base row's realized writeback (which no edit touches) before the edited rows use it."""
    def __init__(self):
        self.on = False
        self.heads = {}     # layer -> LongTensor of head ids
        self.prev = {}
        self.st = None

    def reset(self):
        self.prev = {}
        self.st = dict(n_pairs=0, n_F=0, m1_applied=0, m2_applied=0, m1_own_infeasible=0, m2_own_infeasible=0,
                       m1_norm_dev_max=0.0, m2_norm_reduced=0, m2_counts_exact=0, budget_dev_max=0.0, budget_ok=0,
                       base_bad_frac=0.0, base_lost_frac=0.0, base_rev_frac=0.0, m1_bad_after_frac=0.0,
                       m1_change_rel=0.0, m2_alpha_mean=0.0, m2_edit_frac=0.0)


MECH = Mech()


def _norm(x):
    return x.flatten(-2).norm(dim=-1)


def m1_edit(e, bad):
    """M1: zero the error on lost / reversed elements (the update is realized exactly), rescale the remaining error so
    the head's residual error norm is unchanged. Returns new error, feasible mask [nh], change norm [nh]."""
    keep = ~bad
    en, ek = _norm(e), _norm(e * keep)
    s = en / ek.clamp_min(1e-30)
    e1 = torch.where(bad, torch.zeros_like(e), e * s[:, None, None])
    c1 = _norm(e1 - e)
    ok = (ek > 0) & torch.isfinite(s) & (en > 0) & (c1 > 0)   # c1 > 0: there is a lost / reversed update to remove
    return e1, ok, c1


def m2_edit(u, r, e, step, c1, lost, rev, iters=8):
    """M2: shrink the error, e -> (1 - alpha) e on an element set m, with alpha ||e_m|| = c1 (M1's change norm on the
    same writeback), excluding every element whose lost / reversed category would change, so the per-element categories
    (hence both counts) stay exactly the same. Feasible when 0 < alpha < 2 (the residual magnitude is reduced) and no
    category changes."""
    m = e != 0
    alpha = None
    for _ in range(iters):
        em = _norm(e * m)
        alpha = c1 / em.clamp_min(1e-30)
        r2 = r - alpha[:, None, None] * e * m
        l2, v2 = cats(u, r2, step)
        ch = ((l2 != lost) | (v2 != rev)) & m
        if not bool(ch.any()):
            break
        m = m & ~ch
    em = _norm(e * m)
    alpha = c1 / em.clamp_min(1e-30)
    e2 = e - alpha[:, None, None] * e * m
    l2, v2 = cats(u, u + e2, step)
    exact = ((l2 == lost) & (v2 == rev)).flatten(-2).all(-1)
    ok = (em > 0) & (alpha < 2) & exact & torch.isfinite(alpha)
    return e2, ok, alpha, m.float().flatten(-2).mean(-1)


def mech_quant(S, l):
    Q, step = q_step(S, WB.bits[l], WB.w[l])
    if not MECH.on:
        return Q
    if l in MECH.heads and l in MECH.prev:
        hs = MECH.heads[l]
        P = MECH.prev[l]
        Sc, Qh, Ph, st = S[:, hs], Q[:, hs], P[:, hs], step[:, hs]
        u, r, e = Sc - Ph, Qh - Ph, Qh - Sc
        lost, rev = cats(u, r, st)
        bad = lost | rev
        nh = hs.numel()
        # feasibility on the base row (row 0)
        _, ok1b, c1b = m1_edit(e[0], bad[0])
        _, ok2b, _, _ = m2_edit(u[0], r[0], e[0], st[0], c1b, lost[0], rev[0])
        F = ok1b & ok2b
        S_ = MECH.st
        S_["n_pairs"] += nh
        S_["n_F"] += int(F.sum())
        S_["base_bad_frac"] += float(bad[0].float().mean()) * nh
        S_["base_lost_frac"] += float(lost[0].float().mean()) * nh
        S_["base_rev_frac"] += float(rev[0].float().mean()) * nh
        # rows 1 / 2: M1 / M2 on their own writebacks; M2's budget = M1's change norm on that same writeback. An edit is
        # applied only where F holds AND both rows' own edits are feasible, so M1 and M2 are edited on the SAME pairs.
        e1, ok1, c1 = m1_edit(e[1], bad[1])
        _, ok1o, c1o = m1_edit(e[2], bad[2])
        e2, ok2, al, frac = m2_edit(u[2], r[2], e[2], st[2], c1o, lost[2], rev[2])
        ap = F & ok1 & ok1o & ok2
        ap1 = ap2 = ap
        S_["m1_applied"] += int(ap.sum())
        S_["m2_applied"] += int(ap.sum())
        S_["m1_own_infeasible"] += int((F & ~ok1).sum())
        S_["m2_own_infeasible"] += int((F & ~(ok1o & ok2)).sum())
        if bool(ap1.any()):
            dev = (_norm(e1[ap1]) / _norm(e[1][ap1]) - 1).abs().max()
            S_["m1_norm_dev_max"] = max(S_["m1_norm_dev_max"], float(dev))
            la, ra = cats(u[1][ap1], u[1][ap1] + e1[ap1], st[1][ap1])
            S_["m1_bad_after_frac"] += float((la | ra).float().flatten(-2).mean(-1).sum())
            S_["m1_change_rel"] += float((c1[ap1] / _norm(e[1][ap1])).sum())
        if bool(ap2.any()):
            S_["m2_norm_reduced"] += int((_norm(e2[ap2]) < _norm(e[2][ap2])).sum())
            l2, v2 = cats(u[2][ap2], u[2][ap2] + e2[ap2], st[2][ap2])
            S_["m2_counts_exact"] += int(((l2.flatten(-2).sum(-1) == lost[2][ap2].flatten(-2).sum(-1)) &
                                          (v2.flatten(-2).sum(-1) == rev[2][ap2].flatten(-2).sum(-1))).sum())
            bd = (_norm(e2[ap2] - e[2][ap2]) / c1o[ap2] - 1).abs()
            S_["budget_dev_max"] = max(S_["budget_dev_max"], float(bd.max()))
            S_["budget_ok"] += int((bd <= 0.02).sum())
            S_["m2_alpha_mean"] += float(al[ap2].sum())
            S_["m2_edit_frac"] += float(frac[ap2].sum())
        new1 = torch.where(ap1[:, None, None], Sc[1] + e1, Qh[1])
        new2 = torch.where(ap2[:, None, None], Sc[2] + e2, Qh[2])
        Q = Q.clone()
        Q[1, hs] = new1
        Q[2, hs] = new2
    MECH.prev[l] = Q
    return Q
